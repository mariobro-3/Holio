"""
Security, input validation, resource limits, and safe I/O utilities for Holio.

Pure Python (no UI dependencies) so desktop and headless/server integrations
share identical security guarantees.
"""
from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
import tempfile
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps


class HolioError(Exception):
    """Base exception for Holio core operations."""


class ValidationError(HolioError):
    """Raised when user or file input fails validation."""


class SecurityError(HolioError):
    """Raised when an operation violates a security boundary."""


class ResourceLimitError(HolioError):
    """Raised when an operation would exceed safe memory or CPU limits."""


@dataclass(frozen=True)
class ResourceLimits:
    """Configurable hard bounds protecting memory and CPU against malformed inputs."""

    max_image_file_bytes: int = 50 * 1024 * 1024  # 50 MB
    max_image_pixels: int = 50_000_000            # 50 megapixels
    max_image_edge: int = 8000                    # Max width/height after load
    max_json_bytes: int = 2 * 1024 * 1024         # 2 MB
    max_json_depth: int = 16
    max_svg_bytes: int = 1 * 1024 * 1024          # 1 MB
    max_svg_path_length: int = 65_536
    max_svg_path_points: int = 4096
    max_holes: int = 250_000
    max_grid_candidates: int = 1_500_000
    max_export_canvas_pixels: int = 120_000_000   # ~360 MB peak RGB buffer
    max_voronoi_seeds: int = 25_000
    max_polygon_sides: int = 64
    max_log_display_bytes: int = 256 * 1024       # 256 KB


DEFAULT_LIMITS = ResourceLimits()

ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "BMP", "TIFF", "WEBP", "GIF"})

_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]{1,}:")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Strict SVG path data tokenization: commands or numbers only.
_SVG_PATH_ALLOWED_RE = re.compile(
    r"^[MmLlHhVvCcSsQqTtAaZz0-9eE.+\-,\s]+$"
)
_SVG_PATH_TOKEN_RE = re.compile(
    r"([MmLlHhVvCcSsQqTtAaZz])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
)

_FORBIDDEN_SVG_TAGS = frozenset(
    {
        "script",
        "foreignobject",
        "iframe",
        "object",
        "embed",
        "audio",
        "video",
        "image",
        "use",
        "handler",
        "animate",
        "animatemotion",
        "animatetransform",
        "set",
        "feimage",
    }
)

_DANGEROUS_URI_RE = re.compile(r"(?i)\b(?:javascript|vbscript|data|file)\s*:")


def is_finite_number(value: Any) -> bool:
    """Return True if value is an int/float (not bool) and finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def require_finite_float(
    value: Any,
    name: str,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    """Validate and return a finite float within optional inclusive bounds."""
    if isinstance(value, bool):
        raise ValidationError(f"{name} must be a number, not bool.")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a valid number.") from exc
    if not math.isfinite(f):
        raise ValidationError(f"{name} must be finite (got {value!r}).")
    if min_val is not None and f < min_val:
        raise ValidationError(f"{name} must be >= {min_val} (got {f}).")
    if max_val is not None and f > max_val:
        raise ValidationError(f"{name} must be <= {max_val} (got {f}).")
    return f


def clamp_finite_float(value: Any, default: float, min_val: float, max_val: float) -> float:
    """Coerce value to a finite float and clamp to [min_val, max_val]."""
    if isinstance(value, bool):
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(min_val, min(max_val, f))


def clamp_int(value: Any, default: int, min_val: int, max_val: int) -> int:
    """Coerce value to an int and clamp to [min_val, max_val]."""
    if isinstance(value, bool):
        return default
    try:
        if isinstance(value, float) and not math.isfinite(value):
            return default
        i = int(round(float(value))) if isinstance(value, float) else int(value)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, i))


def validate_local_file_path(
    path: Any,
    *,
    must_exist: bool = False,
    require_regular_file: bool = True,
    allow_symlinks: bool = True,
) -> str:
    """Validate a local filesystem path against network/UNC, device, and injection risks.

    Blocks:
    - Non-string, empty, null-byte, or control-character paths
    - UNC / SMB network paths (``\\\\server\\share`` or ``//server/share``) to prevent
      outbound credential (NTLM) leaks on Windows
    - URI schemes (``http://``, ``file://``, etc.) while permitting Windows drive letters
    - Windows reserved device filenames (``CON``, ``NUL``, ``COM1``, etc.)
    - Non-regular files (e.g., FIFOs, device nodes, directories) when ``must_exist=True``
    """
    if not isinstance(path, str) or not path.strip():
        raise ValidationError("File path must be a non-empty string.")
    if "\x00" in path or _CONTROL_CHARS_RE.search(path) or "\n" in path or "\r" in path:
        raise SecurityError("File path contains forbidden control characters.")

    raw = path.strip()

    # Reject UNC / network paths (both backslash and forward-slash forms)
    if raw.startswith("\\\\") or raw.startswith("//"):
        raise SecurityError("Network/UNC file paths are not allowed for security reasons.")

    # Reject URL schemes (2+ chars before ':'), allowing single-letter Windows drive C:\
    if _URL_SCHEME_RE.match(raw):
        raise SecurityError("URL schemes are not allowed in local file paths.")

    # Check every path component for Windows reserved device names
    normalized_parts = re.split(r"[\\/]+", raw)
    for part in normalized_parts:
        if not part:
            continue
        stem = part.split(".")[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise SecurityError(f"Reserved device name not permitted in path: {part!r}")

    expanded = os.path.abspath(os.path.expanduser(raw))

    if not allow_symlinks and os.path.islink(expanded):
        raise SecurityError("Symlink paths are not permitted for this operation.")

    if must_exist:
        try:
            st = os.stat(expanded) if allow_symlinks else os.lstat(expanded)
        except OSError as exc:
            raise ValidationError(f"File does not exist or is inaccessible: {os.path.basename(expanded)}") from exc
        if require_regular_file and not stat.S_ISREG(st.st_mode):
            raise SecurityError("Path must refer to a regular file.")

    return expanded


def is_path_within_directory(target_path: str, base_dir: str) -> bool:
    """Return True if canonical ``target_path`` resides inside canonical ``base_dir``."""
    try:
        real_base = os.path.realpath(base_dir)
        real_target = os.path.realpath(target_path)
        return os.path.commonpath([real_base, real_target]) == real_base
    except (ValueError, OSError):
        return False


def ensure_secure_dir(path: str) -> str:
    """Create a directory (if needed) with owner-only (0o700) permissions on POSIX."""
    os.makedirs(path, mode=0o700, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    return path


def get_user_data_dir(app_name: str = "Holio") -> str:
    """Return a secure per-user application data directory."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", app_name) or "Holio"
    try:
        if sys.platform.startswith("win"):
            root = os.getenv("APPDATA") or os.path.expanduser("~\\AppData\\Roaming")
        elif sys.platform == "darwin":
            root = os.path.expanduser("~/Library/Application Support")
        else:
            root = os.getenv("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
        path = os.path.join(root, safe_name)
        return ensure_secure_dir(path)
    except OSError:
        return os.path.abspath(".")


def atomic_write_bytes(path: str, data: bytes, *, restrict_permissions: bool = False) -> str:
    """Atomically write bytes to ``path`` using a same-directory temporary file."""
    target = validate_local_file_path(path, must_exist=False)
    parent = os.path.dirname(target) or "."
    if not os.path.isdir(parent):
        raise ValidationError(f"Destination directory does not exist: {parent}")

    if os.path.exists(target) and not os.path.isfile(target):
        raise SecurityError("Destination exists and is not a regular file.")

    tmp_path: str | None = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=".holio_tmp_", dir=parent)
        fd_owned = True
        try:
            if restrict_permissions and os.name == "posix":
                try:
                    os.fchmod(fd, 0o600)
                except OSError:
                    pass
            f = os.fdopen(fd, "wb")
            fd_owned = False
            with f:
                f.write(data)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
        except Exception:
            if fd_owned:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def atomic_write_text(
    path: str, text: str, *, encoding: str = "utf-8", restrict_permissions: bool = False
) -> str:
    """Atomically write UTF-8 text to ``path``."""
    return atomic_write_bytes(
        path, text.encode(encoding), restrict_permissions=restrict_permissions
    )


def sanitize_log_text(text: Any, max_len: int = 512) -> str:
    """Neutralize control characters, ANSI escapes, and CRLF log injection."""
    s = str(text)
    s = _ANSI_ESCAPE_RE.sub("", s)
    s = s.replace("\r", "\\r").replace("\n", "\\n")
    s = _CONTROL_CHARS_RE.sub("", s)
    if len(s) > max_len:
        s = s[:max_len] + "...[truncated]"
    return s


def read_log_tail(path: str, max_bytes: int = DEFAULT_LIMITS.max_log_display_bytes) -> str:
    """Safely read at most the last ``max_bytes`` of a log file."""
    safe_path = validate_local_file_path(path, must_exist=True, require_regular_file=True)
    size = os.path.getsize(safe_path)
    with open(safe_path, "rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
            raw = f.read(max_bytes)
            prefix = f"[Showing last {max_bytes // 1024} KB of {size // 1024} KB log]\n"
        else:
            raw = f.read()
            prefix = ""
    return prefix + raw.decode("utf-8", errors="replace")


def safe_open_image(path: str, limits: ResourceLimits = DEFAULT_LIMITS) -> Image.Image:
    """Safely open, validate, orient, flatten alpha, and bound-size an image file.

    Defenses:
    - Path validation (blocks UNC/network shares, reserved device names, non-regular files)
    - File byte size limit checked before opening
    - Format allowlist verified against Pillow header probe
    - Decompression-bomb pixel count limit checked before pixel decode
    - No global mutation of ``ImageFile.LOAD_TRUNCATED_IMAGES``
    - Alpha channels composited cleanly onto white rather than turning black
    - Properly closes file handle by returning a detached in-memory copy
    """
    safe_path = validate_local_file_path(path, must_exist=True, require_regular_file=True)
    file_size = os.path.getsize(safe_path)
    if file_size <= 0:
        raise ValidationError("Image file is empty.")
    if file_size > limits.max_image_file_bytes:
        raise ResourceLimitError(
            f"Image file ({file_size / (1024 * 1024):.1f} MB) exceeds safety limit "
            f"({limits.max_image_file_bytes / (1024 * 1024):.0f} MB)."
        )

    prev_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = limits.max_image_pixels
    try:
        with Image.open(safe_path) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise SecurityError(
                    f"Unsupported or disallowed image format: {fmt or 'unknown'}. "
                    f"Allowed formats: {', '.join(sorted(ALLOWED_IMAGE_FORMATS))}."
                )

            w, h = img.size
            if w <= 0 or h <= 0:
                raise ValidationError("Image has invalid dimensions.")
            if w * h > limits.max_image_pixels:
                raise ResourceLimitError(
                    f"Image pixel count ({w}x{h} = {w * h:,}) exceeds safety limit "
                    f"({limits.max_image_pixels:,} pixels)."
                )

            # Force decode while still under MAX_IMAGE_PIXELS protection
            img.load()
            result = img.copy()
    except Image.DecompressionBombError as exc:
        raise ResourceLimitError("Image rejected as potential decompression bomb.") from exc
    except (SecurityError, ValidationError, ResourceLimitError):
        raise
    except Exception as exc:
        raise ValidationError(f"Unsupported or corrupted image file: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max_pixels

    # Apply EXIF orientation if present
    try:
        result = ImageOps.exif_transpose(result)
    except Exception:
        pass

    # Flatten transparency onto white background so transparent edges don't turn black
    if result.mode in ("RGBA", "LA", "PA"):
        rgba = result.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        result = bg
    elif result.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        import numpy as np

        arr = np.asarray(result, dtype=np.float64)
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        if hi > lo + 1e-9:
            scaled = np.clip(np.rint((arr - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8)
        else:
            scaled = np.zeros(arr.shape, dtype=np.uint8)
        result = Image.fromarray(scaled, mode="L")
    elif result.mode not in ("L", "RGB"):
        try:
            result = result.convert("RGB")
        except Exception:
            result = result.convert("L")

    # Downscale very large edges to preserve interactive responsiveness & memory bounds
    w, h = result.size
    if max(w, h) > limits.max_image_edge:
        scale = limits.max_image_edge / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        resample = (
            Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        )
        result = result.resize(new_size, resample)

    return result


# ---------------------------------------------------------------------------
# JSON & Project Schema Validation
# ---------------------------------------------------------------------------

def _reject_json_constant(constant: str) -> None:
    raise ValidationError(f"Non-standard JSON numeric constant not allowed: {constant!r}")


def _check_json_depth(obj: Any, max_depth: int, _depth: int = 0) -> None:
    if _depth > max_depth:
        raise SecurityError(f"JSON nesting depth exceeds maximum allowed ({max_depth}).")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_json_depth(v, max_depth, _depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            _check_json_depth(item, max_depth, _depth + 1)


def safe_load_json(path: str, limits: ResourceLimits = DEFAULT_LIMITS) -> Any:
    """Safely load JSON with file-size, depth, and strict RFC 8259 numeric checks."""
    safe_path = validate_local_file_path(path, must_exist=True, require_regular_file=True)
    file_size = os.path.getsize(safe_path)
    if file_size > limits.max_json_bytes:
        raise ResourceLimitError(
            f"JSON file exceeds maximum allowed size ({limits.max_json_bytes // 1024} KB)."
        )
    with open(safe_path, "r", encoding="utf-8") as f:
        raw = f.read(limits.max_json_bytes + 1)
    if len(raw.encode("utf-8")) > limits.max_json_bytes:
        raise ResourceLimitError("JSON payload exceeds size limit.")
    try:
        data = json.loads(raw, parse_constant=_reject_json_constant)
    except ValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Invalid JSON syntax: {exc.msg}") from exc
    _check_json_depth(data, limits.max_json_depth)
    return data


# Canonical enum allowlists used by both schema validation and solver/UI
VALID_GRID_TYPES = frozenset(
    {"Square", "Hexagonal", "Polar", "Voronoi", "Moiré", "Adaptive Stipple"}
)
VALID_MAPPING_TYPES = frozenset(
    {"Linear", "Quadratic", "Cubic", "Square Root", "Exponential", "Logarithmic", "Power Law"}
)
VALID_SHAPE_TYPES = frozenset({"Circle", "Polygon", "Custom"})
VALID_EDGE_TYPES = frozenset({"Sobel", "Laplacian", "Canny"})
VALID_EMBOSS_DIRECTIONS = frozenset(
    {"North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"}
)
VALID_NOISE_TYPES = frozenset({"Median", "Bilateral"})
VALID_MOIRE_BLENDS = frozenset({"Multiply", "Add", "Minimum", "Maximum"})
VALID_UNITS = frozenset({"Inches", "mm"})
VALID_THEMES = frozenset({"Light", "Dark"})
VALID_LARGER_FOR = frozenset({"Darker areas", "Lighter areas"})
VALID_SOLVER_MODES = frozenset(
    {"Standard", "Area-Preserving", "Relaxed (Lloyd/Force)", "Error-Diffused"}
)
VALID_SAMPLING_MODES = frozenset({"Area Average", "Bilinear", "Point"})
VALID_GAP_STRATEGIES = frozenset({"Shrink", "Relax", "Prune"})

# Schema specification: key -> (kind, constraints)
_FLOAT_FIELDS: dict[str, tuple[float, float]] = {
    "panel_width": (0.01, 10000.0),
    "panel_height": (0.01, 10000.0),
    "brightness": (0.05, 5.0),
    "contrast": (0.05, 5.0),
    "sharpness": (0.0, 5.0),
    "saturation": (0.0, 5.0),
    "gamma": (0.05, 10.0),
    "blur_radius": (0.0, 50.0),
    "unsharp_radius": (0.0, 50.0),
    "edge_detection_strength": (0.0, 1.0),
    "emboss_strength": (0.0, 1.0),
    "noise_reduction_strength": (0.0, 1.0),
    "border_distance": (0.0, 500.0),
    "min_gap": (0.0, 100.0),
    "min_d": (0.001, 100.0),
    "max_d": (0.001, 100.0),
    "dark_percent": (0.0, 49.0),
    "light_percent": (0.0, 49.0),
    "rotation_angle": (-360.0, 360.0),
    "grid_rotation_degrees": (-360.0, 360.0),
    "power_exponent": (0.1, 10.0),
    "polar_center_x": (0.0, 1.0),
    "polar_center_y": (0.0, 1.0),
    "voronoi_min_scale": (0.05, 1.0),
    "voronoi_max_scale": (0.05, 1.0),
    "moire_angle1": (-360.0, 360.0),
    "moire_angle2": (-360.0, 360.0),
    "fill_percent": (0.0, 100.0),
}

_INT_FIELDS: dict[str, tuple[int, int]] = {
    "unsharp_percent": (0, 1000),
    "unsharp_threshold": (0, 255),
    "threshold_grayscale": (0, 255),
    "num_sides": (3, DEFAULT_LIMITS.max_polygon_sides),
    # 0 = automatic (derived from the hole pitch)
    "num_rings": (0, 1000),
    "angular_steps": (0, 1000),
    "voronoi_seeds": (0, DEFAULT_LIMITS.max_voronoi_seeds),
    "moire_frequency1": (1, 1000),
    "moire_frequency2": (1, 1000),
    "lloyd_iterations": (0, 25),
    "random_seed": (0, 2**31 - 1),
}

_BOOL_FIELDS = frozenset(
    {
        "apply_equalize",
        "apply_unsharp",
        "apply_edge_detection",
        "apply_emboss",
        "apply_noise_reduction",
        "include_partial",
        "aspect_ratio_locked",
        "analytics_enabled",
        "area_proportional",
        "enforce_min_gap",
        "center_grid",
    }
)

_ENUM_FIELDS: dict[str, frozenset[str]] = {
    "edge_detection_type": VALID_EDGE_TYPES,
    "emboss_direction": VALID_EMBOSS_DIRECTIONS,
    "noise_reduction_type": VALID_NOISE_TYPES,
    "larger_for": VALID_LARGER_FOR,
    "grid_type": VALID_GRID_TYPES,
    "mapping_type": VALID_MAPPING_TYPES,
    "shape_type": VALID_SHAPE_TYPES,
    "moire_blend_mode": VALID_MOIRE_BLENDS,
    "units": VALID_UNITS,
    "theme": VALID_THEMES,
    "solver_mode": VALID_SOLVER_MODES,
    "sampling_mode": VALID_SAMPLING_MODES,
    "gap_resolution_strategy": VALID_GAP_STRATEGIES,
}


def validate_discrete_diameters(value: Any) -> list[float]:
    """Validate an optional list of discrete CNC tooling diameters."""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        return []

    if len(parts) > 64:
        parts = parts[:64]

    cleaned: list[float] = []
    for item in parts:
        try:
            f = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f) and 0.001 <= f <= 100.0:
            cleaned.append(f)
    return sorted(set(cleaned))


def validate_custom_shape(shape: Any, limits: ResourceLimits = DEFAULT_LIMITS) -> dict[str, Any] | None:
    """Validate and sanitize a custom shape descriptor dict."""
    if shape is None:
        return None
    if not isinstance(shape, dict):
        raise ValidationError("Custom shape must be a dictionary.")

    shape_type = shape.get("type")
    if shape_type not in ("path", "circle", "rect", "polygon"):
        raise ValidationError(f"Unsupported custom shape type: {shape_type!r}")

    sanitized: dict[str, Any] = {
        "type": shape_type,
        "name": sanitize_log_text(shape.get("name", "Custom"), max_len=80),
    }

    if shape_type == "path":
        d = validate_svg_path_d(shape.get("d", ""), limits=limits)
        sanitized["d"] = d
        # Validate or compute normalized polygon points for PNG/DXF fallback
        raw_pts = shape.get("points")
        if raw_pts is not None:
            sanitized["points"] = _validate_point_list(raw_pts, limits)
        else:
            pts = sample_svg_path_to_polygon(d, limits=limits)
            if pts:
                sanitized["points"] = normalize_polygon_points(pts)[0]
    elif shape_type == "circle":
        r = require_finite_float(shape.get("r", 1.0), "circle.r", 1e-4, 1e4)
        sanitized["r"] = r
    elif shape_type == "rect":
        w = require_finite_float(shape.get("width", 1.0), "rect.width", 1e-4, 1e4)
        h = require_finite_float(shape.get("height", 1.0), "rect.height", 1e-4, 1e4)
        sanitized["width"] = w
        sanitized["height"] = h
        half_w = w / max(w, h)
        half_h = h / max(w, h)
        sanitized["points"] = [
            [-half_w, -half_h],
            [half_w, -half_h],
            [half_w, half_h],
            [-half_w, half_h],
        ]
    elif shape_type == "polygon":
        pts = _validate_point_list(shape.get("points"), limits)
        if len(pts) < 3:
            raise ValidationError("Custom polygon must have at least 3 vertices.")
        sanitized["points"] = normalize_polygon_points(pts)[0]

    return sanitized


def _validate_point_list(points: Any, limits: ResourceLimits = DEFAULT_LIMITS) -> list[list[float]]:
    if not isinstance(points, (list, tuple)):
        raise ValidationError("Polygon points must be a list of [x, y] pairs.")
    if len(points) > limits.max_svg_path_points:
        raise ResourceLimitError("Custom shape exceeds maximum vertex count.")
    out: list[list[float]] = []
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValidationError("Each polygon point must be a 2-element [x, y] pair.")
        x = require_finite_float(pt[0], "point.x", -1e6, 1e6)
        y = require_finite_float(pt[1], "point.y", -1e6, 1e6)
        out.append([x, y])
    return out


def validate_state_dict(
    raw_state: Any,
    base_defaults: dict[str, Any],
    limits: ResourceLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Sanitize and schema-validate an untrusted state dictionary against allowed keys."""
    if not isinstance(raw_state, dict):
        raise ValidationError("Project state must be a JSON object.")

    validated: dict[str, Any] = {}
    for key, value in raw_state.items():
        if key not in base_defaults:
            continue  # drop unknown keys silently

        if key in _FLOAT_FIELDS:
            lo, hi = _FLOAT_FIELDS[key]
            validated[key] = clamp_finite_float(value, float(base_defaults[key]), lo, hi)
        elif key in _INT_FIELDS:
            lo, hi = _INT_FIELDS[key]
            validated[key] = clamp_int(value, int(base_defaults[key]), lo, hi)
        elif key in _BOOL_FIELDS:
            if isinstance(value, bool):
                validated[key] = value
            elif isinstance(value, (int, float)) and value in (0, 1):
                validated[key] = bool(value)
            else:
                validated[key] = bool(base_defaults[key])
        elif key in _ENUM_FIELDS:
            if isinstance(value, str) and value in _ENUM_FIELDS[key]:
                validated[key] = value
            else:
                validated[key] = base_defaults[key]
        elif key == "discrete_diameters":
            validated[key] = validate_discrete_diameters(value)
        elif key == "selected_custom_shape":
            try:
                validated[key] = validate_custom_shape(value, limits=limits)
            except HolioError:
                validated[key] = None
        elif key == "custom_svg_shapes":
            if isinstance(value, list):
                shapes = []
                for item in value[:32]:
                    try:
                        s = validate_custom_shape(item, limits=limits)
                        if s is not None:
                            shapes.append(s)
                    except HolioError:
                        continue
                validated[key] = shapes
            else:
                validated[key] = []
        elif key == "mode":
            if isinstance(value, str) and len(value) <= 64:
                validated[key] = sanitize_log_text(value, max_len=64)

    # Cross-field consistency invariants
    min_d = validated.get("min_d", base_defaults.get("min_d", 0.1))
    max_d = validated.get("max_d", base_defaults.get("max_d", 0.5))
    if max_d < min_d:
        validated["max_d"] = min_d

    v_min = validated.get("voronoi_min_scale", base_defaults.get("voronoi_min_scale", 0.3))
    v_max = validated.get("voronoi_max_scale", base_defaults.get("voronoi_max_scale", 0.8))
    if v_max < v_min:
        validated["voronoi_max_scale"] = v_min

    dark_p = validated.get("dark_percent", base_defaults.get("dark_percent", 0.0))
    light_p = validated.get("light_percent", base_defaults.get("light_percent", 0.0))
    if dark_p + light_p >= 98.0:
        scale = 98.0 / (dark_p + light_p)
        validated["dark_percent"] = dark_p * scale
        validated["light_percent"] = light_p * scale

    return validated


def validate_project_payload(
    payload: Any,
    base_defaults: dict[str, Any],
    limits: ResourceLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Validate a complete loaded ``.holio.json`` project file."""
    if not isinstance(payload, dict):
        raise ValidationError("Project file root must be a JSON object.")

    raw_state = payload.get("state")
    if not isinstance(raw_state, dict):
        raise ValidationError("Project file is missing a valid 'state' object.")

    state = validate_state_dict(raw_state, base_defaults, limits=limits)

    safe_image_path: str | None = None
    raw_img_path = payload.get("image_path")
    if raw_img_path is not None:
        if not isinstance(raw_img_path, str):
            raise ValidationError("Project 'image_path' must be a string or null.")
        if raw_img_path.strip():
            # Strictly validate path (rejects UNC paths, URL schemes, device names)
            safe_image_path = validate_local_file_path(raw_img_path, must_exist=False)

    version = str(payload.get("version", "1.0"))[:32]
    return {
        "version": version,
        "state": state,
        "image_path": safe_image_path,
    }


# ---------------------------------------------------------------------------
# Safe SVG Shape Parsing & Sanitization
# ---------------------------------------------------------------------------

def validate_svg_path_d(d: Any, limits: ResourceLimits = DEFAULT_LIMITS) -> str:
    """Strictly validate an SVG path ``d`` attribute string."""
    if not isinstance(d, str):
        raise ValidationError("SVG path 'd' attribute must be a string.")
    cleaned = d.strip()
    if not cleaned:
        raise ValidationError("SVG path 'd' attribute is empty.")
    if len(cleaned) > limits.max_svg_path_length:
        raise ResourceLimitError(
            f"SVG path length ({len(cleaned)}) exceeds safety limit ({limits.max_svg_path_length})."
        )
    if not _SVG_PATH_ALLOWED_RE.match(cleaned):
        raise SecurityError("SVG path 'd' attribute contains disallowed characters.")
    if cleaned[0] not in ("M", "m"):
        raise ValidationError("SVG path 'd' attribute must start with an M/m move command.")

    # Verify every numeric token parses as a bounded finite float
    tokens = _SVG_PATH_TOKEN_RE.findall(cleaned)
    if not tokens:
        raise ValidationError("SVG path contains no valid commands.")
    for cmd, num in tokens:
        if num:
            val = float(num)
            if not math.isfinite(val) or abs(val) > 1e7:
                raise ValidationError(f"SVG path contains non-finite or out-of-range coordinate: {num!r}")
    return cleaned


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _parse_xml_safely(xml_bytes: bytes):
    """Parse XML bytes using defusedxml (or strict DTD/ENTITY rejection fallback)."""
    # Pre-check raw bytes for DOCTYPE / ENTITY even before parser
    head = xml_bytes[:65536]
    if re.search(rb"(?i)<!\s*(?:DOCTYPE|ENTITY)\b", head):
        raise SecurityError("SVG files containing DOCTYPE or ENTITY declarations are rejected.")

    try:
        from defusedxml import ElementTree as SafeET

        return SafeET.fromstring(xml_bytes)
    except ImportError:
        import xml.etree.ElementTree as StdET

        return StdET.fromstring(xml_bytes)


def _audit_svg_tree(root) -> None:
    """Reject dangerous elements, event handlers, and external references in an SVG tree."""
    for elem in root.iter():
        tag = _strip_ns(elem.tag).lower()
        if tag in _FORBIDDEN_SVG_TAGS:
            raise SecurityError(f"Forbidden SVG element <{tag}> rejected.")
        if tag == "style" and elem.text and re.search(r"(?i)(?:url\s*\(|@import|javascript:|expression\s*\()", elem.text):
            raise SecurityError("Unsafe CSS content inside SVG <style> rejected.")
        for attr_name, attr_val in elem.attrib.items():
            local_attr = _strip_ns(attr_name).lower()
            if local_attr.startswith("on"):
                raise SecurityError(f"SVG event handler attribute {local_attr!r} rejected.")
            if local_attr in ("href", "src", "action"):
                raise SecurityError(f"External SVG reference attribute {local_attr!r} rejected.")
            if isinstance(attr_val, str) and _DANGEROUS_URI_RE.search(attr_val):
                raise SecurityError(f"Dangerous URI scheme in SVG attribute {local_attr!r} rejected.")


def normalize_polygon_points(points: list[list[float]]) -> tuple[list[list[float]], str]:
    """Center polygon points at (0, 0) and scale so max vertex distance from origin == 1.0.

    Returns ``(normalized_points, normalized_svg_path_d)``.
    """
    if not points:
        return [], ""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    centered = [[p[0] - cx, p[1] - cy] for p in points]
    max_r = max((math.hypot(x, y) for x, y in centered), default=1.0)
    if max_r <= 1e-12:
        max_r = 1.0
    norm = [[round(x / max_r, 6), round(y / max_r, 6)] for x, y in centered]
    path_parts = [f"M {norm[0][0]:.6g} {norm[0][1]:.6g}"]
    for x, y in norm[1:]:
        path_parts.append(f"L {x:.6g} {y:.6g}")
    path_parts.append("Z")
    return norm, " ".join(path_parts)


def sample_svg_path_to_polygon(
    d: str,
    *,
    samples_per_curve: int = 10,
    limits: ResourceLimits = DEFAULT_LIMITS,
) -> list[list[float]]:
    """Convert a validated SVG path ``d`` string into a 2D polyline/polygon point list.

    Supports M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a (endpoint/chord approx), Z/z.
    """
    d = validate_svg_path_d(d, limits=limits)
    raw_tokens = _SVG_PATH_TOKEN_RE.findall(d)

    points: list[list[float]] = []
    cur_x = 0.0
    cur_y = 0.0
    start_x = 0.0
    start_y = 0.0
    last_ctrl_x = 0.0
    last_ctrl_y = 0.0
    last_cmd = ""

    idx = 0
    n = len(raw_tokens)
    current_cmd: str | None = None

    def next_float() -> float:
        nonlocal idx
        if idx >= n or not raw_tokens[idx][1]:
            raise ValidationError("Unexpected end of SVG path parameters.")
        val = float(raw_tokens[idx][1])
        idx += 1
        return val

    def has_number() -> bool:
        return idx < n and bool(raw_tokens[idx][1])

    def add_point(px: float, py: float) -> None:
        if len(points) >= limits.max_svg_path_points:
            raise ResourceLimitError("SVG path produces too many vertices.")
        points.append([px, py])

    while idx < n:
        cmd_tok, _ = raw_tokens[idx]
        if cmd_tok:
            current_cmd = cmd_tok
            idx += 1
        elif current_cmd is None:
            raise ValidationError("SVG path missing initial command.")

        assert current_cmd is not None
        cmd = current_cmd

        if cmd in ("Z", "z"):
            cur_x, cur_y = start_x, start_y
            last_cmd = cmd
            current_cmd = None
            continue

        if cmd in ("M", "m"):
            x = next_float()
            y = next_float()
            if cmd == "m":
                cur_x += x
                cur_y += y
            else:
                cur_x, cur_y = x, y
            start_x, start_y = cur_x, cur_y
            add_point(cur_x, cur_y)
            last_cmd = cmd
            # Subsequent coordinate pairs after M/m are implicit L/l
            current_cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            while has_number():
                x = next_float()
                y = next_float()
                if cmd == "l":
                    cur_x += x
                    cur_y += y
                else:
                    cur_x, cur_y = x, y
                add_point(cur_x, cur_y)
                last_cmd = cmd
        elif cmd in ("H", "h"):
            while has_number():
                x = next_float()
                cur_x = cur_x + x if cmd == "h" else x
                add_point(cur_x, cur_y)
                last_cmd = cmd
        elif cmd in ("V", "v"):
            while has_number():
                y = next_float()
                cur_y = cur_y + y if cmd == "v" else y
                add_point(cur_x, cur_y)
                last_cmd = cmd
        elif cmd in ("C", "c"):
            while has_number():
                x1, y1 = next_float(), next_float()
                x2, y2 = next_float(), next_float()
                x3, y3 = next_float(), next_float()
                if cmd == "c":
                    x1 += cur_x; y1 += cur_y
                    x2 += cur_x; y2 += cur_y
                    x3 += cur_x; y3 += cur_y
                x0, y0 = cur_x, cur_y
                for s in range(1, samples_per_curve + 1):
                    t = s / samples_per_curve
                    mt = 1.0 - t
                    px = (mt**3) * x0 + 3 * (mt**2) * t * x1 + 3 * mt * (t**2) * x2 + (t**3) * x3
                    py = (mt**3) * y0 + 3 * (mt**2) * t * y1 + 3 * mt * (t**2) * y2 + (t**3) * y3
                    add_point(px, py)
                last_ctrl_x, last_ctrl_y = x2, y2
                cur_x, cur_y = x3, y3
                last_cmd = cmd
        elif cmd in ("S", "s"):
            while has_number():
                x2, y2 = next_float(), next_float()
                x3, y3 = next_float(), next_float()
                if last_cmd in ("C", "c", "S", "s"):
                    x1 = 2 * cur_x - last_ctrl_x
                    y1 = 2 * cur_y - last_ctrl_y
                else:
                    x1, y1 = cur_x, cur_y
                if cmd == "s":
                    x2 += cur_x; y2 += cur_y
                    x3 += cur_x; y3 += cur_y
                x0, y0 = cur_x, cur_y
                for s in range(1, samples_per_curve + 1):
                    t = s / samples_per_curve
                    mt = 1.0 - t
                    px = (mt**3) * x0 + 3 * (mt**2) * t * x1 + 3 * mt * (t**2) * x2 + (t**3) * x3
                    py = (mt**3) * y0 + 3 * (mt**2) * t * y1 + 3 * mt * (t**2) * y2 + (t**3) * y3
                    add_point(px, py)
                last_ctrl_x, last_ctrl_y = x2, y2
                cur_x, cur_y = x3, y3
                last_cmd = cmd
        elif cmd in ("Q", "q"):
            while has_number():
                x1, y1 = next_float(), next_float()
                x2, y2 = next_float(), next_float()
                if cmd == "q":
                    x1 += cur_x; y1 += cur_y
                    x2 += cur_x; y2 += cur_y
                x0, y0 = cur_x, cur_y
                for s in range(1, samples_per_curve + 1):
                    t = s / samples_per_curve
                    mt = 1.0 - t
                    px = (mt**2) * x0 + 2 * mt * t * x1 + (t**2) * x2
                    py = (mt**2) * y0 + 2 * mt * t * y1 + (t**2) * y2
                    add_point(px, py)
                last_ctrl_x, last_ctrl_y = x1, y1
                cur_x, cur_y = x2, y2
                last_cmd = cmd
        elif cmd in ("T", "t"):
            while has_number():
                x2, y2 = next_float(), next_float()
                if last_cmd in ("Q", "q", "T", "t"):
                    x1 = 2 * cur_x - last_ctrl_x
                    y1 = 2 * cur_y - last_ctrl_y
                else:
                    x1, y1 = cur_x, cur_y
                if cmd == "t":
                    x2 += cur_x; y2 += cur_y
                x0, y0 = cur_x, cur_y
                for s in range(1, samples_per_curve + 1):
                    t = s / samples_per_curve
                    mt = 1.0 - t
                    px = (mt**2) * x0 + 2 * mt * t * x1 + (t**2) * x2
                    py = (mt**2) * y0 + 2 * mt * t * y1 + (t**2) * y2
                    add_point(px, py)
                last_ctrl_x, last_ctrl_y = x1, y1
                cur_x, cur_y = x2, y2
                last_cmd = cmd
        elif cmd in ("A", "a"):
            while has_number():
                rx = abs(next_float())
                ry = abs(next_float())
                phi_deg = next_float()
                # SVG 1.1 compact arc syntax allows adjacent flags like "01" or "10"
                flag_tok = raw_tokens[idx][1] if idx < n else ""
                if len(flag_tok) == 2 and flag_tok in ("00", "01", "10", "11"):
                    large_arc = int(flag_tok[0])
                    sweep = int(flag_tok[1])
                    idx += 1
                else:
                    large_arc = int(next_float())
                    sweep = int(next_float())
                ex = next_float()
                ey = next_float()
                if cmd == "a":
                    ex += cur_x
                    ey += cur_y
                arc_pts = _sample_svg_arc(
                    cur_x, cur_y, rx, ry, phi_deg, bool(large_arc), bool(sweep), ex, ey, samples_per_curve
                )
                for px, py in arc_pts:
                    add_point(px, py)
                cur_x, cur_y = ex, ey
                last_cmd = cmd
        else:
            raise ValidationError(f"Unsupported SVG path command: {cmd!r}")

    return points


def _sample_svg_arc(
    x1: float, y1: float, rx: float, ry: float, phi_deg: float,
    large_arc: bool, sweep: bool, x2: float, y2: float, steps: int
) -> list[tuple[float, float]]:
    """Sample an SVG elliptical arc from (x1, y1) to (x2, y2) per SVG 1.1 F.6.5."""
    if (x1 == x2 and y1 == y2) or rx < 1e-9 or ry < 1e-9:
        return [(x2, y2)]

    phi = math.radians(phi_deg % 360.0)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)

    dx2 = (x1 - x2) / 2.0
    dy2 = (y1 - y2) / 2.0
    x1p = cos_phi * dx2 + sin_phi * dy2
    y1p = -sin_phi * dx2 + cos_phi * dy2

    lam = (x1p**2) / (rx**2) + (y1p**2) / (ry**2)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    num = max(0.0, (rx**2) * (ry**2) - (rx**2) * (y1p**2) - (ry**2) * (x1p**2))
    den = (rx**2) * (y1p**2) + (ry**2) * (x1p**2)
    coef = math.sqrt(num / den) if den > 1e-12 else 0.0
    if large_arc == sweep:
        coef = -coef

    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)

    cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) / 2.0
    cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) / 2.0

    def angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = math.hypot(ux, uy) * math.hypot(vx, vy)
        if mag < 1e-12:
            return 0.0
        cos_a = max(-1.0, min(1.0, dot / mag))
        a = math.acos(cos_a)
        if ux * vy - uy * vx < 0:
            a = -a
        return a

    theta1 = angle(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dtheta = angle(
        (x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry
    )
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    out: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = theta1 + dtheta * (i / steps)
        ct = math.cos(t)
        st = math.sin(t)
        px = cos_phi * rx * ct - sin_phi * ry * st + cx
        py = sin_phi * rx * ct + cos_phi * ry * st + cy
        out.append((px, py))
    return out


def parse_safe_svg_shape(
    source: str | bytes,
    *,
    name: str = "Custom Shape",
    limits: ResourceLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Safely parse an SVG file path or raw SVG bytes into a normalized custom shape dict.

    Returns a validated dict with ``type='path'``, unit-normalized ``d`` and ``points``
    centered at (0, 0) with circumradius == 1.0, safe for SVG, PNG, and DXF export.
    """
    if isinstance(source, bytes):
        svg_bytes = source
    elif isinstance(source, str) and source.lstrip().startswith("<"):
        svg_bytes = source.encode("utf-8")
    else:
        safe_path = validate_local_file_path(source, must_exist=True, require_regular_file=True)
        size = os.path.getsize(safe_path)
        if size > limits.max_svg_bytes:
            raise ResourceLimitError(
                f"SVG file ({size // 1024} KB) exceeds maximum size ({limits.max_svg_bytes // 1024} KB)."
            )
        with open(safe_path, "rb") as f:
            svg_bytes = f.read(limits.max_svg_bytes + 1)
        if name == "Custom Shape":
            name = os.path.splitext(os.path.basename(safe_path))[0]

    if len(svg_bytes) > limits.max_svg_bytes:
        raise ResourceLimitError("SVG content exceeds safety size limit.")

    try:
        root = _parse_xml_safely(svg_bytes)
    except (SecurityError, ResourceLimitError):
        raise
    except Exception as exc:
        raise ValidationError(f"Invalid or unsafe SVG XML: {exc}") from exc

    if _strip_ns(root.tag).lower() != "svg":
        raise ValidationError("File is not a valid SVG document (root tag must be <svg>).")

    _audit_svg_tree(root)

    # Extract first usable geometry element
    raw_points: list[list[float]] = []
    for elem in root.iter():
        tag = _strip_ns(elem.tag).lower()
        if tag == "path" and elem.attrib.get("d"):
            raw_points = sample_svg_path_to_polygon(elem.attrib["d"], limits=limits)
            if len(raw_points) >= 3:
                break
        elif tag in ("polygon", "polyline") and elem.attrib.get("points"):
            nums = [float(m) for m in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", elem.attrib["points"])]
            if len(nums) >= 6:
                raw_points = [[nums[i], nums[i + 1]] for i in range(0, len(nums) - 1, 2)]
                break
        elif tag == "rect":
            x = float(elem.attrib.get("x", 0))
            y = float(elem.attrib.get("y", 0))
            w = float(elem.attrib.get("width", 0))
            h = float(elem.attrib.get("height", 0))
            if w > 0 and h > 0:
                raw_points = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
                break
        elif tag == "circle":
            r = float(elem.attrib.get("r", 0))
            if r > 0:
                return {
                    "type": "circle",
                    "name": sanitize_log_text(name, max_len=80),
                    "r": 1.0,
                }
        elif tag == "ellipse":
            rx = float(elem.attrib.get("rx", 0))
            ry = float(elem.attrib.get("ry", 0))
            if rx > 0 and ry > 0:
                raw_points = [
                    [rx * math.cos(2 * math.pi * i / 32), ry * math.sin(2 * math.pi * i / 32)]
                    for i in range(32)
                ]
                break

    if len(raw_points) < 3:
        raise ValidationError("SVG does not contain a supported closed geometry (<path>, <polygon>, <rect>, <circle>, <ellipse>).")

    norm_pts, norm_d = normalize_polygon_points(raw_points)
    return {
        "type": "path",
        "name": sanitize_log_text(name, max_len=80),
        "d": norm_d,
        "points": norm_pts,
    }
