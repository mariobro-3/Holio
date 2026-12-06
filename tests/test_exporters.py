"""Tests for core.exporters (SVG, PNG, DXF) fixes, parity, and security."""
from __future__ import annotations

from io import StringIO
import xml.etree.ElementTree as ET

import ezdxf
import numpy as np
import pytest
from PIL import Image

from core.exporters import Exporters
from core.security import ResourceLimitError, ResourceLimits, SecurityError, parse_safe_svg_shape


@pytest.fixture
def exporter() -> Exporters:
    return Exporters()


@pytest.fixture
def mixed_holes() -> list[dict]:
    star_svg = b'<svg xmlns="http://www.w3.org/2000/svg"><polygon points="50,0 65,35 100,50 65,65 50,100 35,65 0,50 35,35"/></svg>'
    custom_shape = parse_safe_svg_shape(star_svg, name="Star")
    return [
        {"x": 2.0, "y": 2.0, "radius": 0.4, "shape_type": "Circle", "num_sides": None, "rotation_angle": 0.0},
        {"x": 4.0, "y": 2.0, "radius": 0.4, "shape_type": "Polygon", "num_sides": 5, "rotation_angle": 30.0},
        {
            "x": 6.0,
            "y": 2.0,
            "radius": 0.4,
            "shape_type": "VoronoiCell",
            "vertices": [[5.6, 1.6], [6.4, 1.6], [6.5, 2.4], [5.7, 2.3]],
            "num_sides": 4,
            "rotation_angle": 0.0,
        },
        {
            "x": 8.0,
            "y": 2.0,
            "radius": 0.4,
            "shape_type": "CustomPath",
            "custom_shape_data": custom_shape,
            "scale_factor": 0.4,
            "rotation_angle": 20.0,
        },
        # Regression: shape_type="Custom" with no custom_shape_data and num_sides=None previously crashed
        {"x": 2.0, "y": 5.0, "radius": 0.3, "shape_type": "Custom", "num_sides": None, "rotation_angle": 0.0},
    ]


class TestDxfExporter:
    @pytest.mark.parametrize("units,expected_insunits", [("Inches", 1), ("mm", 4)])
    def test_dxf_export_valid_and_parses_cleanly(self, exporter, mixed_holes, units, expected_insunits):
        dxf_bytes = exporter.get_dxf_bytes(mixed_holes, 10.0, 8.0, precision=4, units=units)
        assert isinstance(dxf_bytes, bytes) and len(dxf_bytes) > 500

        doc = ezdxf.read(StringIO(dxf_bytes.decode("utf-8")))
        assert doc.header["$INSUNITS"] == expected_insunits
        assert "Panel" in doc.layers
        assert "Holes" in doc.layers

        msp = doc.modelspace()
        entities = list(msp)
        # 1 panel outline + 5 holes (2 circles + 3 lwpolylines)
        assert len(entities) == 6
        circles = [e for e in entities if e.dxftype() == "CIRCLE"]
        polys = [e for e in entities if e.dxftype() == "LWPOLYLINE"]
        assert len(circles) == 2
        assert len(polys) == 4  # 1 panel + 1 regular polygon + 1 voronoi + 1 custom star

    def test_dxf_polygon_y_flip_matches_svg_orientation(self, exporter):
        # Asymmetric triangle pointing down (+Y in top-down space) at angle=90 deg
        hole = [{"x": 5.0, "y": 3.0, "radius": 1.0, "shape_type": "Polygon", "num_sides": 3, "rotation_angle": 90.0}]
        dxf_bytes = exporter.get_dxf_bytes(hole, 10.0, 10.0, precision=4, units="Inches")
        doc = ezdxf.read(StringIO(dxf_bytes.decode("utf-8")))
        hole_polys = [e for e in doc.modelspace() if e.dxftype() == "LWPOLYLINE" and e.dxf.layer == "Holes"]
        pts = list(hole_polys[0].get_points("xy"))
        # In top-down space, 90 deg vertex is at (5, 4) -> in Y-up DXF (height=10) it MUST be at (5, 6)
        assert any(abs(px - 5.0) < 1e-3 and abs(py - 6.0) < 1e-3 for px, py in pts)


class TestSvgExporter:
    @pytest.mark.parametrize("units,suffix", [("Inches", "in"), ("mm", "mm")])
    def test_svg_has_viewbox_and_renders_all_shapes(self, exporter, mixed_holes, units, suffix):
        svg_bytes = exporter.get_svg_bytes(mixed_holes, 10.0, 8.0, units=units)
        root = ET.fromstring(svg_bytes)
        assert root.attrib["width"].endswith(suffix)
        assert root.attrib["height"].endswith(suffix)
        assert "viewBox" in root.attrib
        # Ensure all 5 holes rendered inside #holes group
        ns = {"svg": "http://www.w3.org/2000/svg"}
        holes_g = root.find(".//svg:g[@id='holes']", ns)
        assert holes_g is not None
        assert len(list(holes_g)) == 5

    def test_svg_rejects_injected_malicious_path_d(self, exporter):
        evil_hole = [
            {
                "x": 2.0,
                "y": 2.0,
                "radius": 0.4,
                "shape_type": "CustomPath",
                "custom_shape_data": {"type": "path", "d": 'M 0 0" onclick="alert(1)'},
                "scale_factor": 0.4,
            }
        ]
        with pytest.raises(SecurityError):
            exporter.get_svg_bytes(evil_hole, 10.0, 10.0)


class TestPngExporter:
    def test_png_renders_all_shapes_including_custom_path(self, exporter, mixed_holes):
        img = exporter.create_png_export(mixed_holes, 10.0, 8.0, 500, 400, supersample_factor=2)
        assert isinstance(img, Image.Image)
        assert img.size == (500, 400)
        arr = np.asarray(img)
        # Check dark pixels exist near each of the 5 hole centers
        for h in mixed_holes:
            cx = int(h["x"] / 10.0 * 500)
            cy = int(h["y"] / 8.0 * 400)
            patch = arr[max(0, cy - 5) : cy + 5, max(0, cx - 5) : cx + 5]
            assert patch.min() < 30

    def test_png_coverage_matches_hole_geometry(self, exporter):
        # Pillow used to paint every hole about one pixel too wide (+30-70% for small holes),
        # so the preview looked darker than what actually gets cut.
        rng = np.random.default_rng(0)
        circles = [
            {"x": 0.5 + i * 0.5, "y": 0.5 + j * 0.5, "radius": float(rng.uniform(0.02, 0.2)), "shape_type": "Circle"}
            for i in range(38)
            for j in range(18)
        ]
        hexes = [
            {"x": 1.0 + i * 1.0, "y": 9.5, "radius": 0.3, "shape_type": "Polygon", "num_sides": 6, "rotation_angle": 10.0}
            for i in range(18)
        ]
        hex_area = 0.5 * 6 * 0.3 ** 2 * np.sin(2 * np.pi / 6)
        for holes, expected_area, tol in (
            (circles, sum(np.pi * h["radius"] ** 2 for h in circles), 0.005),
            (hexes, len(hexes) * hex_area, 0.05),
        ):
            img = exporter.create_png_export(holes, 20.0, 10.0, 800, 400, supersample_factor=2)
            coverage = 1.0 - np.asarray(img.convert("L"), dtype=float) / 255.0
            expected = expected_area / 200.0
            assert abs(coverage.mean() - expected) < tol * expected

    def test_png_enforces_memory_safety_limit(self, exporter, mixed_holes):
        strict = ResourceLimits(max_export_canvas_pixels=100_000)
        # 300x300 = 90k fits if supersample auto-reduces from 3 -> 1
        img = exporter.create_png_export(mixed_holes, 10.0, 10.0, 300, 300, supersample_factor=3, limits=strict)
        assert img.size == (300, 300)
        # 1000x1000 = 1M exceeds base limit -> raises ResourceLimitError before allocation
        with pytest.raises(ResourceLimitError):
            exporter.create_png_export(mixed_holes, 10.0, 10.0, 1000, 1000, supersample_factor=1, limits=strict)
