"""
Core export module for Holio.
Handles SVG, PNG, and DXF export functionality with security validation,
unit support (Inches/mm), custom shape geometry, and exact coordinate parity.
"""
from __future__ import annotations

import math
from io import BytesIO, StringIO
from typing import Any

import ezdxf
import numpy as np
import svgwrite
from PIL import Image, ImageDraw

from core.security import (
    DEFAULT_LIMITS,
    HolioError,
    ResourceLimitError,
    ResourceLimits,
    ValidationError,
    clamp_int,
    is_finite_number,
    require_finite_float,
    sample_svg_path_to_polygon,
    validate_svg_path_d,
)


class Exporters:
    """Handles all SVG, PNG, and DXF export operations."""

    @staticmethod
    def _unit_scale_and_suffix(units: str) -> tuple[float, str]:
        if units == "mm":
            return 25.4, "mm"
        return 1.0, "in"

    @staticmethod
    def _safe_num_sides(hole: dict[str, Any]) -> int:
        return clamp_int(hole.get("num_sides"), 6, 3, DEFAULT_LIMITS.max_polygon_sides)

    @staticmethod
    def _safe_rotation_deg(hole: dict[str, Any]) -> float:
        rot = hole.get("rotation_angle", 0.0)
        return float(rot) if is_finite_number(rot) else 0.0

    @staticmethod
    def _get_custom_polygon_points(hole: dict[str, Any]) -> list[tuple[float, float]] | None:
        """Return world-space (top-down inches) polygon vertices for a CustomPath hole."""
        custom_data = hole.get("custom_shape_data") or {}
        if not isinstance(custom_data, dict):
            return None

        unit_pts = custom_data.get("points")
        if not unit_pts and custom_data.get("type") == "path" and custom_data.get("d"):
            try:
                unit_pts = sample_svg_path_to_polygon(custom_data["d"])
            except HolioError:
                return None

        if not unit_pts or len(unit_pts) < 3:
            return None

        x = float(hole["x"])
        y = float(hole["y"])
        r = float(hole.get("radius", hole.get("scale_factor", 0.0)))
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(r) and r > 0):
            return None

        rot_rad = math.radians(Exporters._safe_rotation_deg(hole))
        cos_a = math.cos(rot_rad)
        sin_a = math.sin(rot_rad)

        out: list[tuple[float, float]] = []
        for pt in unit_pts:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                continue
            ux, uy = float(pt[0]), float(pt[1])
            if not (math.isfinite(ux) and math.isfinite(uy)):
                continue
            sx, sy = ux * r, uy * r
            rx = sx * cos_a - sy * sin_a
            ry = sx * sin_a + sy * cos_a
            out.append((x + rx, y + ry))
        return out if len(out) >= 3 else None

    @staticmethod
    def _regular_polygon_points(
        x: float, y: float, r: float, num_sides: int, rotation_deg: float
    ) -> list[tuple[float, float]]:
        rot_rad = math.radians(rotation_deg)
        step = 2.0 * math.pi / num_sides
        return [
            (x + r * math.cos(i * step + rot_rad), y + r * math.sin(i * step + rot_rad))
            for i in range(num_sides)
        ]

    @staticmethod
    def _dedupe_consecutive_points(
        points: list[tuple[float, float]], eps: float = 1e-9
    ) -> list[tuple[float, float]]:
        if not points:
            return []
        cleaned = [points[0]]
        for pt in points[1:]:
            if math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > eps:
                cleaned.append(pt)
        if len(cleaned) > 1 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= eps:
            cleaned.pop()
        return cleaned

    def create_svg_export(
        self,
        holes_data: list[dict[str, Any]],
        physical_width: float,
        physical_height: float,
        *,
        units: str = "Inches",
        include_panel_outline: bool = True,
        precision: int = 4,
    ) -> bytes:
        """Create a unit-accurate, sanitized SVG vector export from holes data."""
        pw = require_finite_float(physical_width, "physical_width", 1e-4, 1e5)
        ph = require_finite_float(physical_height, "physical_height", 1e-4, 1e5)
        prec = clamp_int(precision, 4, 0, 8)
        scale, suffix = self._unit_scale_and_suffix(units)

        w_out = round(pw * scale, prec)
        h_out = round(ph * scale, prec)

        try:
            dwg = svgwrite.Drawing(
                size=(f"{w_out}{suffix}", f"{h_out}{suffix}"),
                viewBox=f"0 0 {w_out} {h_out}",
                profile="full",
            )

            if include_panel_outline:
                panel_group = dwg.g(id="panel")
                panel_group.add(
                    dwg.rect(
                        insert=(0, 0),
                        size=(w_out, h_out),
                        fill="none",
                        stroke="#888888",
                        stroke_width=round(max(w_out, h_out) * 0.001, prec),
                    )
                )
                dwg.add(panel_group)

            holes_group = dwg.g(id="holes", fill="black")

            for hole in holes_data:
                if not isinstance(hole, dict):
                    continue
                x_raw, y_raw, r_raw = hole.get("x"), hole.get("y"), hole.get("radius")
                if not (is_finite_number(x_raw) and is_finite_number(y_raw) and is_finite_number(r_raw)):
                    continue
                x = float(x_raw) * scale
                y = float(y_raw) * scale
                r = float(r_raw) * scale
                if r <= 0:
                    continue

                shape_type = hole.get("shape_type", "Circle")

                if shape_type == "Circle" or (shape_type == "Custom" and not hole.get("custom_shape_data")):
                    holes_group.add(
                        dwg.circle(
                            center=(round(x, prec), round(y, prec)),
                            r=round(r, prec),
                        )
                    )
                elif shape_type == "VoronoiCell":
                    vertices = hole.get("vertices") or []
                    pts = [
                        (round(float(vx) * scale, prec), round(float(vy) * scale, prec))
                        for vx, vy in vertices
                        if is_finite_number(vx) and is_finite_number(vy)
                    ]
                    pts = self._dedupe_consecutive_points(pts)
                    if len(pts) >= 3:
                        holes_group.add(dwg.polygon(pts))
                elif shape_type == "CustomPath":
                    custom_data = hole.get("custom_shape_data") or {}
                    rot = self._safe_rotation_deg(hole)
                    path_d = custom_data.get("d", "") if isinstance(custom_data, dict) else ""
                    if path_d:
                        # Strictly validate SVG path data before embedding
                        safe_d = validate_svg_path_d(path_d)
                        transform_parts = [f"translate({round(x, prec)},{round(y, prec)})"]
                        if abs(rot) > 1e-6:
                            transform_parts.append(f"rotate({round(rot, prec)})")
                        transform_parts.append(f"scale({round(r, prec)})")
                        g = dwg.g(transform=" ".join(transform_parts))
                        g.add(dwg.path(d=safe_d))
                        holes_group.add(g)
                    else:
                        poly = self._get_custom_polygon_points(hole)
                        if poly:
                            pts = [(round(px * scale, prec), round(py * scale, prec)) for px, py in poly]
                            holes_group.add(dwg.polygon(pts))
                        else:
                            holes_group.add(dwg.circle(center=(round(x, prec), round(y, prec)), r=round(r, prec)))
                else:
                    # Regular polygon
                    num_sides = self._safe_num_sides(hole)
                    rot = self._safe_rotation_deg(hole)
                    pts = self._regular_polygon_points(x, y, r, num_sides, rot)
                    pts_rounded = [(round(px, prec), round(py, prec)) for px, py in pts]
                    holes_group.add(dwg.polygon(pts_rounded))

            dwg.add(holes_group)
            return dwg.tostring().encode("utf-8")
        except HolioError:
            raise
        except Exception as exc:
            raise HolioError(f"Error creating SVG: {exc}") from exc

    def create_png_export(
        self,
        holes_data: list[dict[str, Any]],
        physical_width: float,
        physical_height: float,
        width_px: int,
        height_px: int,
        supersample_factor: int = 2,
        *,
        limits: ResourceLimits = DEFAULT_LIMITS,
    ) -> Image.Image:
        """Create an anti-aliased PNG raster image from holes data with bounded memory usage."""
        pw = require_finite_float(physical_width, "physical_width", 1e-4, 1e5)
        ph = require_finite_float(physical_height, "physical_height", 1e-4, 1e5)
        ss = clamp_int(supersample_factor, 2, 1, 4)

        try:
            panel_aspect = pw / ph
            w_px = int(width_px)
            h_px = int(height_px)
            if w_px <= 0 and h_px <= 0:
                raise ValidationError("PNG width_px and height_px cannot both be <= 0.")
            if h_px <= 0:
                h_px = max(1, int(round(w_px / panel_aspect)))
            if w_px <= 0:
                w_px = max(1, int(round(h_px * panel_aspect)))

            out_aspect = w_px / h_px
            if abs(out_aspect - panel_aspect) > 1e-3:
                h_px = max(1, int(round(w_px / panel_aspect)))

            base_pixels = w_px * h_px
            if base_pixels > limits.max_export_canvas_pixels:
                raise ResourceLimitError(
                    f"Requested PNG dimensions ({w_px}x{h_px} = {base_pixels:,} px) exceed safety limit "
                    f"({limits.max_export_canvas_pixels:,} px)."
                )

            # Reduce supersampling automatically if supersampled canvas would exceed memory safety bound
            while ss > 1 and (w_px * ss) * (h_px * ss) > limits.max_export_canvas_pixels:
                ss -= 1

            canvas_w = int(w_px * ss)
            canvas_h = int(h_px * ss)

            png_img = Image.new("RGB", (canvas_w, canvas_h), "white")
            draw = ImageDraw.Draw(png_img)
            ppi = canvas_w / pw

            for hole in holes_data:
                if not isinstance(hole, dict):
                    continue
                x_raw, y_raw, r_raw = hole.get("x"), hole.get("y"), hole.get("radius")
                if not (is_finite_number(x_raw) and is_finite_number(y_raw) and is_finite_number(r_raw)):
                    continue
                x_in, y_in, r_in = float(x_raw), float(y_raw), float(r_raw)
                if r_in <= 0:
                    continue

                cx_px = x_in * ppi
                cy_px = y_in * ppi
                r_px = r_in * ppi
                shape_type = hole.get("shape_type", "Circle")

                if shape_type == "Circle" or (shape_type == "Custom" and not hole.get("custom_shape_data")):
                    draw.ellipse((cx_px - r_px, cy_px - r_px, cx_px + r_px, cy_px + r_px), fill="black")
                elif shape_type == "CustomPath":
                    poly = self._get_custom_polygon_points(hole)
                    if poly and len(poly) >= 3:
                        pts = [(px * ppi, py * ppi) for px, py in poly]
                        draw.polygon(pts, fill="black")
                    else:
                        draw.ellipse((cx_px - r_px, cy_px - r_px, cx_px + r_px, cy_px + r_px), fill="black")
                elif shape_type == "VoronoiCell":
                    vertices = hole.get("vertices") or []
                    pts = [
                        (float(vx) * ppi, float(vy) * ppi)
                        for vx, vy in vertices
                        if is_finite_number(vx) and is_finite_number(vy)
                    ]
                    if len(pts) >= 3:
                        draw.polygon(pts, fill="black")
                else:
                    num_sides = self._safe_num_sides(hole)
                    rot = self._safe_rotation_deg(hole)
                    pts = self._regular_polygon_points(cx_px, cy_px, r_px, num_sides, rot)
                    if len(pts) >= 3:
                        draw.polygon(pts, fill="black")

            if ss > 1:
                resample = (
                    Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
                )
                png_img = png_img.resize((w_px, h_px), resample)

            return png_img
        except HolioError:
            raise
        except Exception as exc:
            raise HolioError(f"Error creating PNG: {exc}") from exc

    def create_dxf_export(
        self,
        holes_data: list[dict[str, Any]],
        physical_width: float,
        physical_height: float,
        precision: int | None = None,
        *,
        units: str = "Inches",
    ) -> bytes:
        """Create a CNC/CAD-ready DXF R2018 file with organized layers and exact geometry."""
        pw = require_finite_float(physical_width, "physical_width", 1e-4, 1e5)
        ph = require_finite_float(physical_height, "physical_height", 1e-4, 1e5)
        prec = clamp_int(precision, 4, 0, 8) if precision is not None else None
        scale, _ = self._unit_scale_and_suffix(units)

        w_out = pw * scale
        h_out = ph * scale

        try:
            doc = ezdxf.new(dxfversion="R2018", setup=True)
            msp = doc.modelspace()

            # Configure CAD units and precision headers
            doc.header["$INSUNITS"] = 4 if units == "mm" else 1  # 4=mm, 1=Inches
            doc.header["$MEASUREMENT"] = 1 if units == "mm" else 0  # 1=Metric, 0=Imperial
            doc.header["$LUNITS"] = 2  # Decimal
            doc.header["$LUPREC"] = prec if prec is not None else 4
            doc.header["$AUNITS"] = 0  # Decimal degrees
            doc.header["$AUPREC"] = 2

            if "Holes" not in doc.layers:
                doc.layers.new(
                    name="Holes",
                    dxfattribs={"color": 7, "linetype": "CONTINUOUS", "lineweight": 25},
                )
            if "Panel" not in doc.layers:
                doc.layers.new(
                    name="Panel",
                    dxfattribs={"color": 8, "linetype": "CONTINUOUS", "lineweight": 35},
                )

            def rnd(v: float) -> float:
                return round(v, prec) if prec is not None else v

            # Panel outline (always included in extents)
            outline = [
                (rnd(0.0), rnd(0.0)),
                (rnd(w_out), rnd(0.0)),
                (rnd(w_out), rnd(h_out)),
                (rnd(0.0), rnd(h_out)),
            ]
            msp.add_lwpolyline(outline, close=True, dxfattribs={"layer": "Panel", "color": 8})

            ext_min_x, ext_min_y = 0.0, 0.0
            ext_max_x, ext_max_y = w_out, h_out

            def expand_extents(px: float, py: float) -> None:
                nonlocal ext_min_x, ext_min_y, ext_max_x, ext_max_y
                ext_min_x = min(ext_min_x, px)
                ext_min_y = min(ext_min_y, py)
                ext_max_x = max(ext_max_x, px)
                ext_max_y = max(ext_max_y, py)

            for hole in holes_data:
                if not isinstance(hole, dict):
                    continue
                x_raw, y_raw, r_raw = hole.get("x"), hole.get("y"), hole.get("radius")
                if not (is_finite_number(x_raw) and is_finite_number(y_raw) and is_finite_number(r_raw)):
                    continue
                x_in, y_in, r_in = float(x_raw), float(y_raw), float(r_raw)
                if r_in <= 0:
                    continue

                x = x_in * scale
                y_flipped = h_out - (y_in * scale)
                radius = r_in * scale
                shape_type = hole.get("shape_type", "Circle")

                if shape_type == "Circle" or (shape_type == "Custom" and not hole.get("custom_shape_data")):
                    rad_out = rnd(radius)
                    if rad_out <= 0:
                        continue
                    cx_out, cy_out = rnd(x), rnd(y_flipped)
                    msp.add_circle(
                        center=(cx_out, cy_out, 0.0),
                        radius=rad_out,
                        dxfattribs={"layer": "Holes", "color": 7},
                    )
                    expand_extents(cx_out - rad_out, cy_out - rad_out)
                    expand_extents(cx_out + rad_out, cy_out + rad_out)
                elif shape_type == "VoronoiCell":
                    vertices = hole.get("vertices") or []
                    pts = [
                        (rnd(float(vx) * scale), rnd(h_out - float(vy) * scale))
                        for vx, vy in vertices
                        if is_finite_number(vx) and is_finite_number(vy)
                    ]
                    pts = self._dedupe_consecutive_points(pts)
                    if len(pts) >= 3:
                        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "Holes", "color": 7})
                        for px, py in pts:
                            expand_extents(px, py)
                elif shape_type == "CustomPath":
                    poly = self._get_custom_polygon_points(hole)
                    if poly and len(poly) >= 3:
                        pts = [(rnd(px * scale), rnd(h_out - py * scale)) for px, py in poly]
                        pts = self._dedupe_consecutive_points(pts)
                        if len(pts) >= 3:
                            msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "Holes", "color": 7})
                            for px, py in pts:
                                expand_extents(px, py)
                    else:
                        rad_out = rnd(radius)
                        if rad_out > 0:
                            cx_out, cy_out = rnd(x), rnd(y_flipped)
                            msp.add_circle(
                                center=(cx_out, cy_out, 0.0),
                                radius=rad_out,
                                dxfattribs={"layer": "Holes", "color": 7},
                            )
                            expand_extents(cx_out - rad_out, cy_out - rad_out)
                            expand_extents(cx_out + rad_out, cy_out + rad_out)
                else:
                    # Compute vertices in top-down space first, then Y-flip for exact SVG/PNG parity
                    num_sides = self._safe_num_sides(hole)
                    rot = self._safe_rotation_deg(hole)
                    poly_top_down = self._regular_polygon_points(x_in, y_in, r_in, num_sides, rot)
                    pts = [(rnd(px * scale), rnd(h_out - py * scale)) for px, py in poly_top_down]
                    pts = self._dedupe_consecutive_points(pts)
                    if len(pts) >= 3:
                        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "Holes", "color": 7})
                        for px, py in pts:
                            expand_extents(px, py)

            doc.header["$EXTMIN"] = (rnd(ext_min_x), rnd(ext_min_y), 0.0)
            doc.header["$EXTMAX"] = (rnd(ext_max_x), rnd(ext_max_y), 0.0)

            # ezdxf.write requires a text stream (StringIO), not BytesIO
            text_buffer = StringIO()
            doc.write(text_buffer)
            return text_buffer.getvalue().encode("utf-8")
        except HolioError:
            raise
        except Exception as exc:
            raise HolioError(f"Error creating DXF: {exc}") from exc

    def get_svg_bytes(
        self,
        holes_data: list[dict[str, Any]],
        physical_width: float,
        physical_height: float,
        *,
        units: str = "Inches",
        include_panel_outline: bool = True,
        precision: int = 4,
    ) -> bytes:
        """Get SVG as UTF-8 bytes for saving."""
        return self.create_svg_export(
            holes_data,
            physical_width,
            physical_height,
            units=units,
            include_panel_outline=include_panel_outline,
            precision=precision,
        )

    def get_png_bytes(
        self,
        holes_data: list[dict[str, Any]],
        physical_width: float,
        physical_height: float,
        width_px: int,
        height_px: int,
        supersample_factor: int = 2,
        *,
        limits: ResourceLimits = DEFAULT_LIMITS,
    ) -> bytes:
        """Get PNG as bytes for saving."""
        png_img = self.create_png_export(
            holes_data,
            physical_width,
            physical_height,
            width_px,
            height_px,
            supersample_factor,
            limits=limits,
        )
        buf = BytesIO()
        png_img.save(buf, format="PNG")
        return buf.getvalue()

    def get_dxf_bytes(
        self,
        holes_data: list[dict[str, Any]],
        physical_width: float,
        physical_height: float,
        precision: int | None = None,
        *,
        units: str = "Inches",
    ) -> bytes:
        """Get DXF as UTF-8 bytes for saving."""
        return self.create_dxf_export(
            holes_data,
            physical_width,
            physical_height,
            precision=precision,
            units=units,
        )
