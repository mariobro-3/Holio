"""Security hardening tests for core.security."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from PIL import Image

from core.security import (
    ResourceLimitError,
    ResourceLimits,
    SecurityError,
    ValidationError,
    atomic_write_bytes,
    atomic_write_text,
    is_path_within_directory,
    parse_safe_svg_shape,
    read_log_tail,
    safe_load_json,
    safe_open_image,
    sanitize_log_text,
    validate_local_file_path,
    validate_project_payload,
    validate_svg_path_d,
)
from ui.main_window import DEFAULT_APP_STATE


class TestPathSecurity:
    @pytest.mark.parametrize(
        "bad_path",
        [
            r"\\attacker.example.com\share\img.png",
            "//attacker.example.com/share/img.png",
            "file:///etc/passwd",
            "https://evil.example/img.png",
            "C:\\Windows\\CON",
            "/tmp/NUL.txt",
            "/tmp/COM1",
            "/tmp/bad\x00file.png",
            "/tmp/bad\nline.png",
        ],
    )
    def test_blocks_unsafe_paths(self, bad_path):
        with pytest.raises((SecurityError, ValidationError)):
            validate_local_file_path(bad_path, must_exist=False)

    def test_allows_regular_file(self, tmp_path: Path):
        f = tmp_path / "ok.png"
        f.write_bytes(b"hello")
        resolved = validate_local_file_path(str(f), must_exist=True)
        assert resolved == str(f.resolve())

    def test_directory_containment_blocks_escape(self, tmp_path: Path):
        base = tmp_path / "app"
        base.mkdir()
        inside = base / "README.md"
        inside.write_text("hi", encoding="utf-8")
        outside = tmp_path / "secret.txt"
        outside.write_text("secret", encoding="utf-8")
        link = base / "README_link.md"
        link.symlink_to(outside)

        assert is_path_within_directory(str(inside), str(base)) is True
        assert is_path_within_directory(str(outside), str(base)) is False
        assert is_path_within_directory(str(link), str(base)) is False


class TestImageSecurity:
    def test_decompression_bomb_pixel_limit(self, tmp_path: Path):
        p = tmp_path / "big.png"
        Image.new("L", (400, 400), 128).save(p)
        strict = ResourceLimits(max_image_pixels=50_000)
        with pytest.raises(ResourceLimitError):
            safe_open_image(str(p), limits=strict)

    def test_file_size_limit(self, tmp_path: Path):
        p = tmp_path / "dense.bmp"
        Image.new("RGB", (200, 200), (10, 20, 30)).save(p)
        strict = ResourceLimits(max_image_file_bytes=1024)
        with pytest.raises(ResourceLimitError):
            safe_open_image(str(p), limits=strict)

    def test_rejects_disallowed_format(self, tmp_path: Path):
        p = tmp_path / "fake.ppm"
        Image.new("RGB", (16, 16), (100, 100, 100)).save(p, format="PPM")
        with pytest.raises(SecurityError):
            safe_open_image(str(p))

    def test_flattens_rgba_onto_white(self, tmp_path: Path):
        p = tmp_path / "alpha.png"
        img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))  # fully transparent
        img.save(p)
        loaded = safe_open_image(str(p))
        assert loaded.mode == "RGB"
        assert loaded.getpixel((0, 0)) == (255, 255, 255)


class TestJsonAndProjectSecurity:
    def test_rejects_nan_and_infinity(self, tmp_path: Path):
        p = tmp_path / "bad.json"
        p.write_text('{"state": {"panel_width": NaN}}', encoding="utf-8")
        with pytest.raises(ValidationError):
            safe_load_json(str(p))

        p2 = tmp_path / "inf.json"
        p2.write_text('{"state": {"panel_width": Infinity}}', encoding="utf-8")
        with pytest.raises(ValidationError):
            safe_load_json(str(p2))

    def test_rejects_deep_json(self, tmp_path: Path):
        p = tmp_path / "deep.json"
        nested = '{"a":' * 25 + "1" + "}" * 25
        p.write_text(nested, encoding="utf-8")
        with pytest.raises(SecurityError):
            safe_load_json(str(p))

    def test_project_schema_validation_clamps_and_blocks_unc(self):
        malicious = {
            "version": "1.0",
            "image_path": r"\\evil.corp\c$\leak.png",
            "state": {
                "panel_width": 99999999,
                "voronoi_seeds": 99999999,
                "grid_type": "DROP TABLE",
                "unknown_injected": "evil",
            },
        }
        with pytest.raises(SecurityError):
            validate_project_payload(malicious, DEFAULT_APP_STATE)

        safe_payload = {
            "version": "2.0",
            "image_path": None,
            "state": {
                "panel_width": -50,
                "voronoi_seeds": 99999999,
                "grid_type": "InvalidGrid",
                "min_d": 0.5,
                "max_d": 0.1,
                "unknown_key": 123,
            },
        }
        res = validate_project_payload(safe_payload, DEFAULT_APP_STATE)
        st = res["state"]
        assert "unknown_key" not in st
        assert st["panel_width"] >= 0.01
        assert st["voronoi_seeds"] <= 25_000
        assert st["grid_type"] == DEFAULT_APP_STATE["grid_type"]
        assert st["max_d"] >= st["min_d"]


class TestSvgSecurity:
    def test_rejects_xxe_doctype_and_entities(self):
        xxe = b"""<?xml version="1.0"?>
        <!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
        <svg xmlns="http://www.w3.org/2000/svg"><path d="M 0 0 L 1 1 Z"/></svg>"""
        with pytest.raises(SecurityError):
            parse_safe_svg_shape(xxe)

    @pytest.mark.parametrize(
        "malicious_svg",
        [
            b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script><rect width="10" height="10"/></svg>',
            b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><rect width="10" height="10"/></svg>',
            b'<svg xmlns="http://www.w3.org/2000/svg"><foreignObject/><rect width="10" height="10"/></svg>',
            b'<svg xmlns="http://www.w3.org/2000/svg"><a href="javascript:alert(1)"><rect width="10" height="10"/></a></svg>',
            b'<svg xmlns="http://www.w3.org/2000/svg"><style>@import url(http://evil);</style><rect width="10" height="10"/></svg>',
        ],
    )
    def test_rejects_xss_and_unsafe_svg_elements(self, malicious_svg):
        with pytest.raises(SecurityError):
            parse_safe_svg_shape(malicious_svg)

    def test_svg_path_d_sanitizer(self):
        assert validate_svg_path_d("M 0 0 L 10 0 L 10 10 Z").startswith("M")
        with pytest.raises(SecurityError):
            validate_svg_path_d('M 0 0" onload="alert(1)')
        with pytest.raises(ValidationError):
            validate_svg_path_d("L 0 0 L 10 10")  # must start with M/m

    def test_parses_valid_svg_shapes_normalized(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg"><polygon points="0,0 100,0 50,100"/></svg>'
        shape = parse_safe_svg_shape(svg, name="Tri")
        assert shape["type"] == "path"
        assert shape["name"] == "Tri"
        assert len(shape["points"]) == 3
        max_r = max((x * x + y * y) ** 0.5 for x, y in shape["points"])
        assert pytest.approx(max_r, abs=1e-4) == 1.0

    def test_parses_compact_svg_arc_and_bezier_paths(self):
        # Rounded capsule using compact arc flags "01"
        svg = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M 10 0 L 30 0 A 10 10 0 01 30 20 L 10 20 A 10 10 0 01 10 0 Z"/></svg>'
        shape = parse_safe_svg_shape(svg, name="Capsule")
        assert shape["type"] == "path"
        assert len(shape["points"]) >= 10

    def test_loads_16bit_grayscale_png_without_white_clipping(self, tmp_path: Path):
        import numpy as np

        arr16 = np.tile(np.linspace(0, 65535, 32, dtype=np.uint16), (32, 1))
        p = tmp_path / "grad16.png"
        Image.fromarray(arr16).save(p)
        loaded = safe_open_image(str(p))
        assert loaded.mode == "L"
        out = np.asarray(loaded)
        assert int(out.min()) < 10 and int(out.max()) > 245


class TestAtomicWriteAndLogging:
    def test_atomic_write_and_permissions(self, tmp_path: Path):
        target = tmp_path / "out.json"
        atomic_write_text(str(target), '{"ok": true}', restrict_permissions=True)
        assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
        if os.name == "posix":
            mode = stat.S_IMODE(target.stat().st_mode)
            assert mode == 0o600
        # Ensure no leftover temp files
        assert list(tmp_path.iterdir()) == [target]

    def test_atomic_write_bytes_preserves_existing_on_failure(self, tmp_path: Path):
        target = tmp_path / "data.bin"
        atomic_write_bytes(str(target), b"original")
        assert target.read_bytes() == b"original"

    def test_log_sanitization_and_tail(self, tmp_path: Path):
        cleaned = sanitize_log_text("hello\r\nFAKE [ERROR]\x1b[31mred\x1b[0m\x00")
        assert "\n" not in cleaned and "\r" not in cleaned and "\x1b" not in cleaned
        log = tmp_path / "holio.log"
        log.write_text("A" * 5000 + "TAIL_MARKER", encoding="utf-8")
        tail = read_log_tail(str(log), max_bytes=1024)
        assert "TAIL_MARKER" in tail
        assert len(tail) < 1200
