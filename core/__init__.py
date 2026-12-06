"""
Holio core processing package (UI-independent).
"""
from core.exporters import Exporters
from core.hole_generator import HoleGenerator
from core.image_processor import ImageProcessor
from core.pattern_solver import PatternSolver, SolverConfig, SolverMetrics, SolverResult
from core.security import (
    DEFAULT_LIMITS,
    HolioError,
    ResourceLimitError,
    ResourceLimits,
    SecurityError,
    ValidationError,
    atomic_write_bytes,
    atomic_write_text,
    parse_safe_svg_shape,
    safe_load_json,
    safe_open_image,
    validate_project_payload,
    validate_state_dict,
)

__all__ = [
    "DEFAULT_LIMITS",
    "Exporters",
    "HoleGenerator",
    "HolioError",
    "ImageProcessor",
    "PatternSolver",
    "ResourceLimitError",
    "ResourceLimits",
    "SecurityError",
    "SolverConfig",
    "SolverMetrics",
    "SolverResult",
    "ValidationError",
    "atomic_write_bytes",
    "atomic_write_text",
    "parse_safe_svg_shape",
    "safe_load_json",
    "safe_open_image",
    "validate_project_payload",
    "validate_state_dict",
]
