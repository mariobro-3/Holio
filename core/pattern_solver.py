"""
Upgraded Pattern Solver Engine for Holio.

Features:
- Vectorized NumPy/SciPy geometry and area-averaged anti-aliased image sampling
- Physically accurate open-area mapping (A proportional to d^2) and discrete CNC tooling quantization
- Serpentine Floyd-Steinberg & hexagonal error-diffusion tonal solver
- Bounded mirrored-wall Voronoi with density-weighted Lloyd CVT relaxation and exact edge-inradius inset
- Adaptive Stipple (importance-sampled blue-noise + Lloyd/force relaxation) grid mode
- Exact chord-spaced Polar lattice with optional center hole and staggered rings
- Panel-centered, inverse-rotated corner-bounded Square, Hexagonal, and Moiré lattices
- Global KD-tree spatial constraint & collision solver guaranteeing min_gap web thickness
- Cooperative cancellation support and detailed manufacturing/quality metrics
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import QhullError, Voronoi, cKDTree

from core.security import (
    DEFAULT_LIMITS,
    HolioError,
    ResourceLimitError,
    ResourceLimits,
    VALID_GAP_STRATEGIES,
    VALID_GRID_TYPES,
    VALID_MAPPING_TYPES,
    VALID_MOIRE_BLENDS,
    VALID_SAMPLING_MODES,
    VALID_SHAPE_TYPES,
    VALID_SOLVER_MODES,
    ValidationError,
    clamp_finite_float,
    clamp_int,
    require_finite_float,
    sample_svg_path_to_polygon,
    validate_custom_shape,
    validate_discrete_diameters,
)

# Automatic Adaptive Stipple dot count as a fraction of "one dot per hole-pitch cell": dots
# cluster in dark areas, so filling every cell would overpack them past the minimum gap.
_STIPPLE_AUTO_FILL = 0.75


@dataclass
class SolverConfig:
    """Validated configuration for a pattern solve."""

    physical_width: float = 48.0
    physical_height: float = 48.0
    horizontal_spacing: float = 0.58
    vertical_spacing: float = 0.58
    grid_type: str = "Square"
    min_d: float = 0.1
    max_d: float = 0.5
    min_gap: float = 0.08
    border_distance: float = 0.25
    include_partial: bool = False

    mapping_type: str = "Linear"
    invert_mapping: bool = False
    power_exponent: float = 2.0
    dark_percent: float = 0.0
    light_percent: float = 0.0
    threshold_grayscale: int = 0
    fill_percent: float = 100.0

    shape_type: str = "Circle"
    num_sides: int = 6
    rotation_angle: float = 0.0
    selected_custom_shape: dict[str, Any] | None = None
    grid_rotation_degrees: float = 0.0

    # Polar parameters (0 = automatic: rings and holes spaced by the hole pitch)
    num_rings: int = 0
    angular_steps: int = 0
    polar_center_x: float = 0.5
    polar_center_y: float = 0.5

    # Voronoi / Stipple parameters (0 seeds = automatic, derived from panel area and hole pitch)
    voronoi_seeds: int = 0
    voronoi_min_scale: float = 0.3
    voronoi_max_scale: float = 0.8

    # Moiré parameters
    cellsize: float | None = None
    moire_frequency1: int = 50
    moire_frequency2: int = 52
    moire_angle1: float = 0.0
    moire_angle2: float = 5.0
    moire_blend_mode: str = "Multiply"

    # Upgraded solver controls
    solver_mode: str = "Area-Preserving"
    sampling_mode: str = "Area Average"
    area_proportional: bool = True
    enforce_min_gap: bool = True
    gap_resolution_strategy: str = "Shrink"
    center_grid: bool = True
    lloyd_iterations: int = 3
    random_seed: int = 42
    discrete_diameters: list[float] = field(default_factory=list)

    def validated(self, limits: ResourceLimits = DEFAULT_LIMITS) -> SolverConfig:
        """Return a sanitized, bounds-checked copy of this config."""
        pw = require_finite_float(self.physical_width, "physical_width", 1e-3, 10000.0)
        ph = require_finite_float(self.physical_height, "physical_height", 1e-3, 10000.0)
        min_d = require_finite_float(self.min_d, "min_d", 1e-4, 100.0)
        max_d = require_finite_float(self.max_d, "max_d", 1e-4, 100.0)
        if max_d < min_d:
            max_d = min_d
        min_gap = require_finite_float(self.min_gap, "min_gap", 0.0, 100.0)
        border = require_finite_float(self.border_distance, "border_distance", 0.0, 500.0)

        default_pitch = max(max_d + min_gap, 1e-3)
        hs = clamp_finite_float(self.horizontal_spacing, default_pitch, 1e-4, 1000.0)
        vs = clamp_finite_float(self.vertical_spacing, default_pitch, 1e-4, 1000.0)
        if self.horizontal_spacing <= 0:
            hs = default_pitch
        if self.vertical_spacing <= 0:
            vs = default_pitch

        grid_type = self.grid_type if self.grid_type in VALID_GRID_TYPES else "Square"
        mapping_type = self.mapping_type if self.mapping_type in VALID_MAPPING_TYPES else "Linear"
        shape_type = self.shape_type if self.shape_type in VALID_SHAPE_TYPES else "Circle"
        moire_blend = (
            self.moire_blend_mode if self.moire_blend_mode in VALID_MOIRE_BLENDS else "Multiply"
        )
        solver_mode = (
            self.solver_mode if self.solver_mode in VALID_SOLVER_MODES else "Area-Preserving"
        )
        sampling_mode = (
            self.sampling_mode if self.sampling_mode in VALID_SAMPLING_MODES else "Area Average"
        )
        gap_strategy = (
            self.gap_resolution_strategy
            if self.gap_resolution_strategy in VALID_GAP_STRATEGIES
            else "Shrink"
        )

        dark_p = clamp_finite_float(self.dark_percent, 0.0, 0.0, 49.0)
        light_p = clamp_finite_float(self.light_percent, 0.0, 0.0, 49.0)
        if dark_p + light_p >= 98.0:
            s = 98.0 / (dark_p + light_p)
            dark_p *= s
            light_p *= s

        v_min = clamp_finite_float(self.voronoi_min_scale, 0.3, 0.05, 1.0)
        v_max = clamp_finite_float(self.voronoi_max_scale, 0.8, v_min, 1.0)

        custom_shape = None
        if self.selected_custom_shape is not None:
            custom_shape = validate_custom_shape(self.selected_custom_shape, limits=limits)

        cellsize = None
        if self.cellsize is not None:
            cs = clamp_finite_float(self.cellsize, 0.0, 0.0, 1000.0)
            if cs > 0:
                cellsize = cs

        angular_steps = clamp_int(self.angular_steps, 0, 0, 1000)
        if 0 < angular_steps < 3:
            angular_steps = 3

        # Standard sizes holes by diameter; Area-Preserving and Error-Diffused always work in
        # open-area space; only Relaxed honours the user's area-proportional preference.
        area_proportional = {
            "Standard": False,
            "Area-Preserving": True,
            "Error-Diffused": True,
        }.get(solver_mode, bool(self.area_proportional))

        return SolverConfig(
            physical_width=pw,
            physical_height=ph,
            horizontal_spacing=hs,
            vertical_spacing=vs,
            grid_type=grid_type,
            min_d=min_d,
            max_d=max_d,
            min_gap=min_gap,
            border_distance=border,
            include_partial=bool(self.include_partial),
            mapping_type=mapping_type,
            invert_mapping=bool(self.invert_mapping),
            power_exponent=clamp_finite_float(self.power_exponent, 2.0, 0.1, 10.0),
            dark_percent=dark_p,
            light_percent=light_p,
            threshold_grayscale=clamp_int(self.threshold_grayscale, 0, 0, 255),
            fill_percent=clamp_finite_float(self.fill_percent, 100.0, 0.0, 100.0),
            shape_type=shape_type,
            num_sides=clamp_int(self.num_sides, 6, 3, limits.max_polygon_sides),
            rotation_angle=clamp_finite_float(self.rotation_angle, 0.0, -360.0, 360.0),
            selected_custom_shape=custom_shape,
            grid_rotation_degrees=clamp_finite_float(self.grid_rotation_degrees, 0.0, -360.0, 360.0),
            num_rings=clamp_int(self.num_rings, 0, 0, 1000),
            angular_steps=angular_steps,
            polar_center_x=clamp_finite_float(self.polar_center_x, 0.5, 0.0, 1.0),
            polar_center_y=clamp_finite_float(self.polar_center_y, 0.5, 0.0, 1.0),
            voronoi_seeds=clamp_int(self.voronoi_seeds, 0, 0, limits.max_voronoi_seeds),
            voronoi_min_scale=v_min,
            voronoi_max_scale=v_max,
            cellsize=cellsize,
            moire_frequency1=clamp_int(self.moire_frequency1, 50, 1, 1000),
            moire_frequency2=clamp_int(self.moire_frequency2, 52, 1, 1000),
            moire_angle1=clamp_finite_float(self.moire_angle1, 0.0, -360.0, 360.0),
            moire_angle2=clamp_finite_float(self.moire_angle2, 5.0, -360.0, 360.0),
            moire_blend_mode=moire_blend,
            solver_mode=solver_mode,
            sampling_mode=sampling_mode,
            area_proportional=area_proportional,
            enforce_min_gap=bool(self.enforce_min_gap),
            gap_resolution_strategy=gap_strategy,
            center_grid=bool(self.center_grid),
            lloyd_iterations=clamp_int(self.lloyd_iterations, 3, 0, 25),
            random_seed=clamp_int(self.random_seed, 42, 0, 2**31 - 1),
            discrete_diameters=validate_discrete_diameters(self.discrete_diameters),
        )


@dataclass
class SolverMetrics:
    """Manufacturing & tonal accuracy metrics from a pattern solve."""

    hole_count: int = 0
    open_area_percent: float = 0.0
    total_cut_length: float = 0.0
    min_achieved_gap: float | None = None
    min_edge_clearance: float | None = None
    overlap_count: int = 0
    tonal_rmse: float = 0.0
    solve_time_ms: float = 0.0
    solver_iterations: int = 0
    clipped_by_limit: bool = False


@dataclass
class SolverResult:
    """Complete result returned by PatternSolver.solve()."""

    holes: list[dict[str, Any]]
    metrics: SolverMetrics
    warnings: list[str] = field(default_factory=list)


class PatternSolver:
    """Vectorized, constraint-enforced perforation pattern solver engine."""

    def __init__(self, limits: ResourceLimits = DEFAULT_LIMITS):
        self.limits = limits

    def solve(
        self,
        gray: Image.Image,
        config: SolverConfig,
        *,
        cancel_event: threading.Event | None = None,
    ) -> SolverResult:
        """Generate a validated, constraint-verified hole pattern and metrics."""
        t0 = time.perf_counter()
        if not isinstance(gray, Image.Image):
            raise ValidationError("Solver input image must be a PIL Image.")
        if gray.width <= 0 or gray.height <= 0:
            raise ValidationError("Solver input image has invalid dimensions.")

        cfg = config.validated(self.limits)
        warnings: list[str] = []
        if cfg.solver_mode == "Error-Diffused" and cfg.grid_type not in ("Square", "Hexagonal"):
            warnings.append(
                "Error diffusion works on Square and Hexagonal grids only; "
                "this grid used Area-Preserving sizing."
            )

        if cfg.fill_percent <= 0.0:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SolverResult(
                holes=[],
                metrics=SolverMetrics(solve_time_ms=elapsed),
                warnings=warnings,
            )

        gray_l = gray if gray.mode == "L" else gray.convert("L")
        raw_u8 = np.asarray(gray_l, dtype=np.float64)

        pitch = self._estimate_pitch(cfg)
        sampled_field, norm_field = self._prepare_tone_fields(raw_u8, cfg, pitch)

        if cancel_event is not None and cancel_event.is_set():
            return SolverResult(holes=[], metrics=SolverMetrics(), warnings=["Cancelled"])

        solver_iterations = 0
        if cfg.grid_type == "Square":
            holes, solver_iterations = self._solve_square_grid(
                sampled_field, norm_field, cfg, cancel_event
            )
        elif cfg.grid_type == "Hexagonal":
            holes, solver_iterations = self._solve_hexagonal_grid(
                sampled_field, norm_field, cfg, cancel_event
            )
        elif cfg.grid_type == "Polar":
            holes, solver_iterations = self._solve_polar_grid(
                sampled_field, norm_field, cfg, cancel_event
            )
        elif cfg.grid_type == "Voronoi":
            holes, solver_iterations = self._solve_voronoi_grid(
                sampled_field, norm_field, cfg, cancel_event
            )
        elif cfg.grid_type == "Moiré":
            holes, solver_iterations = self._solve_moire_grid(
                sampled_field, norm_field, cfg, cancel_event
            )
        elif cfg.grid_type == "Adaptive Stipple":
            holes, solver_iterations = self._solve_adaptive_stipple(
                sampled_field, norm_field, cfg, cancel_event
            )
        else:
            holes, solver_iterations = self._solve_square_grid(
                sampled_field, norm_field, cfg, cancel_event
            )

        if cancel_event is not None and cancel_event.is_set():
            return SolverResult(holes=[], metrics=SolverMetrics(), warnings=["Cancelled"])

        # Apply fill percentage gating accurately
        if cfg.fill_percent < 100.0 and holes:
            holes = self._apply_fill_gating(holes, sampled_field, cfg)

        # Global KD-tree spatial constraint & collision solver (for non-VoronoiCell holes)
        if cfg.enforce_min_gap and holes and cfg.grid_type != "Voronoi":
            strategy = (
                "Relax"
                if cfg.solver_mode == "Relaxed (Lloyd/Force)"
                else cfg.gap_resolution_strategy
            )
            holes, extra_iters = self._resolve_min_gap_constraints(
                holes, cfg, strategy=strategy, cancel_event=cancel_event
            )
            solver_iterations += extra_iters

        clipped_by_limit = False
        if len(holes) > self.limits.max_holes:
            # Keep largest holes up to max_holes safety cap
            holes.sort(key=lambda h: h.get("radius", 0.0), reverse=True)
            holes = holes[: self.limits.max_holes]
            clipped_by_limit = True
            warnings.append(
                f"Pattern capped at {self.limits.max_holes:,} holes to stay within resource limits."
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = self._compute_metrics(
            holes, norm_field, cfg, elapsed_ms, solver_iterations, clipped_by_limit
        )
        return SolverResult(holes=holes, metrics=metrics, warnings=warnings)

    # -----------------------------------------------------------------------
    # Tone Field & Mapping Pipeline
    # -----------------------------------------------------------------------

    @staticmethod
    def _estimate_pitch(cfg: SolverConfig) -> float:
        if cfg.grid_type in ("Voronoi", "Adaptive Stipple") and cfg.voronoi_seeds > 0:
            area = max(
                1e-6,
                max(0.0, cfg.physical_width - 2 * cfg.border_distance)
                * max(0.0, cfg.physical_height - 2 * cfg.border_distance),
            )
            return math.sqrt(area / cfg.voronoi_seeds)
        if cfg.grid_type == "Moiré" and cfg.cellsize:
            return cfg.cellsize
        return max(min(cfg.horizontal_spacing, cfg.vertical_spacing), cfg.max_d + cfg.min_gap, 1e-3)

    def _seed_count(
        self, cfg: SolverConfig, width: float, height: float, *, auto_fill: float = 1.0
    ) -> int:
        """Configured seed count, or (when 0) one seed per hole-pitch cell like the regular grids."""
        if cfg.voronoi_seeds > 0:
            return cfg.voronoi_seeds
        pitch = max(cfg.max_d + cfg.min_gap, 1e-3)
        auto = int(round(auto_fill * max(0.0, width) * max(0.0, height) / (pitch * pitch)))
        return max(1, min(self.limits.max_voronoi_seeds, auto))

    @staticmethod
    def _effective_dies(cfg: SolverConfig) -> np.ndarray | None:
        """Sorted punch-die diameters usable for this config (those within [min_d, max_d] if any)."""
        if not cfg.discrete_diameters:
            return None
        tools = np.sort(np.array(cfg.discrete_diameters, dtype=np.float64))
        in_range = tools[(tools >= cfg.min_d - 1e-9) & (tools <= cfg.max_d + 1e-9)]
        return in_range if in_range.size > 0 else tools

    @staticmethod
    def _prepare_tone_fields(
        raw_u8: np.ndarray, cfg: SolverConfig, pitch: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build anti-aliased luminance field and percentile-clipped [0, 1] tone field."""
        h_px, w_px = raw_u8.shape

        if cfg.sampling_mode == "Area Average" and h_px > 2 and w_px > 2:
            pitch_px_x = pitch * (w_px / cfg.physical_width)
            pitch_px_y = pitch * (h_px / cfg.physical_height)
            sigma_x = min(w_px * 0.25, max(0.0, 0.35 * pitch_px_x))
            sigma_y = min(h_px * 0.25, max(0.0, 0.35 * pitch_px_y))
            if sigma_x > 0.35 or sigma_y > 0.35:
                sampled_field = ndimage.gaussian_filter(
                    raw_u8, sigma=(sigma_y, sigma_x), mode="nearest"
                )
            else:
                sampled_field = raw_u8
        else:
            sampled_field = raw_u8

        # Percentile clipping (dark_percent / light_percent)
        if cfg.dark_percent > 0.0 or cfg.light_percent > 0.0:
            p_lo = float(np.percentile(sampled_field, cfg.dark_percent)) if cfg.dark_percent > 0.0 else 0.0
            p_hi = (
                float(np.percentile(sampled_field, 100.0 - cfg.light_percent))
                if cfg.light_percent > 0.0
                else 255.0
            )
            if p_hi - p_lo > 1e-6:
                clipped = np.clip(sampled_field, p_lo, p_hi)
                norm_field = (clipped - p_lo) / (p_hi - p_lo)
            else:
                norm_field = np.clip(sampled_field / 255.0, 0.0, 1.0)
        else:
            norm_field = np.clip(sampled_field / 255.0, 0.0, 1.0)

        return sampled_field, norm_field

    @staticmethod
    def _sample_field(
        field: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
        physical_width: float,
        physical_height: float,
        sampling_mode: str,
    ) -> np.ndarray:
        """Vectorized bilinear or nearest-neighbor sampling of a 2D image field."""
        h_px, w_px = field.shape
        if w_px == 1 and h_px == 1:
            return np.full(xs.shape, float(field[0, 0]), dtype=np.float64)

        fx = np.clip((xs / physical_width) * max(1, w_px - 1), 0.0, max(0, w_px - 1))
        fy = np.clip((ys / physical_height) * max(1, h_px - 1), 0.0, max(0, h_px - 1))

        if sampling_mode == "Point":
            ix = np.rint(fx).astype(np.intp)
            iy = np.rint(fy).astype(np.intp)
            return field[iy, ix]

        x0 = np.floor(fx).astype(np.intp)
        y0 = np.floor(fy).astype(np.intp)
        x1 = np.minimum(x0 + 1, w_px - 1)
        y1 = np.minimum(y0 + 1, h_px - 1)
        wx = fx - x0
        wy = fy - y0

        v00 = field[y0, x0]
        v10 = field[y0, x1]
        v01 = field[y1, x0]
        v11 = field[y1, x1]

        return (
            v00 * (1.0 - wx) * (1.0 - wy)
            + v10 * wx * (1.0 - wy)
            + v01 * (1.0 - wx) * wy
            + v11 * wx * wy
        )

    @staticmethod
    def apply_mapping(
        norm: np.ndarray, mapping_type: str, power_exponent: float = 2.0
    ) -> np.ndarray:
        """Apply nonlinear tonal transfer curve to normalized values in [0, 1]."""
        v = np.clip(norm, 0.0, 1.0)
        if mapping_type == "Quadratic":
            return v * v
        if mapping_type == "Cubic":
            return v * v * v
        if mapping_type == "Square Root":
            return np.sqrt(v)
        if mapping_type == "Exponential":
            return (np.exp(v) - 1.0) / (math.e - 1.0)
        if mapping_type == "Logarithmic":
            return np.log1p(v * 9.0) / math.log(10.0)
        if mapping_type == "Power Law":
            return np.power(v, power_exponent)
        return v

    def _norm_to_weights(self, norm_vals: np.ndarray, cfg: SolverConfig) -> np.ndarray:
        """Convert normalized luminance [0, 1] to hole size weights [0, 1] (1.0 = max_d)."""
        v = (1.0 - norm_vals) if cfg.invert_mapping else norm_vals
        mapped = self.apply_mapping(v, cfg.mapping_type, cfg.power_exponent)
        return np.clip(1.0 - mapped, 0.0, 1.0)

    @staticmethod
    def _threshold_mask(tone_vals: np.ndarray, cfg: SolverConfig) -> np.ndarray:
        """Return True where a hole may be placed under the grayscale threshold.

        The threshold always removes holes from the tones that would get the *smallest*
        holes first: the lightest areas when larger holes go to darker areas, the darkest
        areas when larger holes go to lighter areas. 0 disables the cutoff.
        """
        t = cfg.threshold_grayscale
        if t <= 0:
            return np.ones(np.shape(tone_vals), dtype=bool)
        if cfg.invert_mapping:
            return tone_vals >= t
        return tone_vals <= 255.0 - t

    @staticmethod
    def _weights_to_diameters(weights: np.ndarray, cfg: SolverConfig) -> np.ndarray:
        """Convert hole weights [0, 1] to physical diameters using area or linear mapping."""
        w = np.clip(weights, 0.0, 1.0)
        if cfg.area_proportional:
            d2 = (cfg.min_d ** 2) + w * ((cfg.max_d ** 2) - (cfg.min_d ** 2))
            d = np.sqrt(np.maximum(d2, 0.0))
        else:
            d = cfg.min_d + w * (cfg.max_d - cfg.min_d)

        tools = PatternSolver._effective_dies(cfg)
        if tools is not None:
            idx = np.abs(d[:, None] - tools[None, :]).argmin(axis=1)
            d = tools[idx]
        return d

    def _apply_fill_gating(
        self, holes: list[dict[str, Any]], tone_field: np.ndarray, cfg: SolverConfig
    ) -> list[dict[str, Any]]:
        """Filter holes to keep only the configured fill_percent coverage fraction."""
        if cfg.fill_percent >= 100.0:
            return holes
        if cfg.fill_percent <= 0.0:
            return []

        xs = np.array([h["x"] for h in holes], dtype=np.float64)
        ys = np.array([h["y"] for h in holes], dtype=np.float64)
        pvals = self._sample_field(
            tone_field, xs, ys, cfg.physical_width, cfg.physical_height, "Bilinear"
        )
        if cfg.invert_mapping:
            thr = float(np.percentile(tone_field, 100.0 - cfg.fill_percent))
            keep = pvals >= thr
        else:
            thr = float(np.percentile(tone_field, cfg.fill_percent))
            keep = pvals <= thr
        return [h for h, k in zip(holes, keep) if k]

    # -----------------------------------------------------------------------
    # Bounds & Hole Builders
    # -----------------------------------------------------------------------

    @staticmethod
    def _bounds_mask(
        xs: np.ndarray, ys: np.ndarray, rs: np.ndarray, cfg: SolverConfig
    ) -> np.ndarray:
        """Vectorized panel and border clearance check."""
        pw, ph, bd = cfg.physical_width, cfg.physical_height, cfg.border_distance
        if cfg.include_partial:
            return (
                (xs + rs > 0.0)
                & (xs - rs < pw)
                & (ys + rs > 0.0)
                & (ys - rs < ph)
                & (xs >= 0.0)
                & (xs <= pw)
                & (ys >= 0.0)
                & (ys <= ph)
            )
        return (
            (xs - rs >= bd - 1e-9)
            & (xs + rs <= pw - bd + 1e-9)
            & (ys - rs >= bd - 1e-9)
            & (ys + rs <= ph - bd + 1e-9)
        )

    @staticmethod
    def _build_holes_from_arrays(
        xs: np.ndarray, ys: np.ndarray, rs: np.ndarray, cfg: SolverConfig
    ) -> list[dict[str, Any]]:
        """Construct standard hole dictionaries from validated NumPy arrays."""
        if xs.size == 0:
            return []

        custom = cfg.selected_custom_shape
        shape_type = cfg.shape_type
        rot = cfg.rotation_angle
        num_sides = cfg.num_sides if shape_type == "Polygon" else None

        if shape_type == "Custom" and custom is not None:
            ctype = custom.get("type")
            if ctype == "path" or ctype == "polygon" or ctype == "rect":
                return [
                    {
                        "x": float(x),
                        "y": float(y),
                        "radius": float(r),
                        "shape_type": "CustomPath",
                        "custom_shape_data": custom,
                        "scale_factor": float(r),
                        "rotation_angle": rot,
                    }
                    for x, y, r in zip(xs, ys, rs)
                ]
            if ctype == "circle":
                return [
                    {
                        "x": float(x),
                        "y": float(y),
                        "radius": float(r),
                        "shape_type": "Circle",
                        "num_sides": None,
                        "rotation_angle": rot,
                    }
                    for x, y, r in zip(xs, ys, rs)
                ]

        effective_shape = "Circle" if shape_type == "Custom" else shape_type
        return [
            {
                "x": float(x),
                "y": float(y),
                "radius": float(r),
                "shape_type": effective_shape,
                "num_sides": num_sides if effective_shape == "Polygon" else None,
                "rotation_angle": rot,
            }
            for x, y, r in zip(xs, ys, rs)
        ]

    def _compute_rotated_lattice_bounds(
        self,
        basis: np.ndarray,
        origin_x: float,
        origin_y: float,
        theta_rad: float,
        cfg: SolverConfig,
    ) -> tuple[int, int, int, int]:
        """Compute exact minimal (i_min, i_max, j_min, j_max) covering the rotated panel."""
        cos_t = math.cos(theta_rad)
        sin_t = math.sin(theta_rad)
        rot_m = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
        mat = rot_m @ basis
        inv_mat = np.linalg.inv(mat)

        pad = max(cfg.max_d, 0.5)
        corners = np.array(
            [
                [-pad - origin_x, -pad - origin_y],
                [cfg.physical_width + pad - origin_x, -pad - origin_y],
                [cfg.physical_width + pad - origin_x, cfg.physical_height + pad - origin_y],
                [-pad - origin_x, cfg.physical_height + pad - origin_y],
            ],
            dtype=np.float64,
        )
        ij = (inv_mat @ corners.T).T
        i_min = int(math.floor(float(ij[:, 0].min()))) - 1
        i_max = int(math.ceil(float(ij[:, 0].max()))) + 1
        j_min = int(math.floor(float(ij[:, 1].min()))) - 1
        j_max = int(math.ceil(float(ij[:, 1].max()))) + 1

        total = (i_max - i_min + 1) * (j_max - j_min + 1)
        if total > self.limits.max_grid_candidates:
            raise ResourceLimitError(
                f"Grid candidate count ({total:,}) exceeds safety limit "
                f"({self.limits.max_grid_candidates:,}). Increase hole spacing or reduce panel size."
            )
        return i_min, i_max, j_min, j_max

    # -----------------------------------------------------------------------
    # 1. Square Grid Solver (Vectorized + Optional Error Diffusion)
    # -----------------------------------------------------------------------

    def _solve_square_grid(
        self,
        sampled_field: np.ndarray,
        norm_field: np.ndarray,
        cfg: SolverConfig,
        cancel_event: threading.Event | None,
    ) -> tuple[list[dict[str, Any]], int]:
        sx = max(cfg.horizontal_spacing, 1e-4)
        sy = max(cfg.vertical_spacing, 1e-4)

        theta = math.radians(cfg.grid_rotation_degrees)
        origin_x, origin_y = self._lattice_origin(sx, sy, cfg)
        basis = np.array([[sx, 0.0], [0.0, sy]], dtype=np.float64)
        i_min, i_max, j_min, j_max = self._compute_rotated_lattice_bounds(
            basis, origin_x, origin_y, theta, cfg
        )

        ii = np.arange(i_min, i_max + 1, dtype=np.float64)
        jj = np.arange(j_min, j_max + 1, dtype=np.float64)
        I, J = np.meshgrid(ii, jj)  # shape (nrows, ncols)

        cos_t, sin_t = math.cos(theta), math.sin(theta)
        X = origin_x + (I * sx) * cos_t - (J * sy) * sin_t
        Y = origin_y + (I * sx) * sin_t + (J * sy) * cos_t

        in_panel = (X >= 0.0) & (X <= cfg.physical_width) & (Y >= 0.0) & (Y <= cfg.physical_height)

        if cfg.solver_mode == "Error-Diffused":
            return self._diffuse_2d_grid(
                X,
                Y,
                in_panel,
                sampled_field,
                norm_field,
                cfg,
                is_hex=False,
                j_min=j_min,
                cancel_event=cancel_event,
            )

        xs = X[in_panel]
        ys = Y[in_panel]
        if xs.size == 0:
            return [], 1

        tone_vals = self._sample_field(
            sampled_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        norm_vals = self._sample_field(
            norm_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )

        valid = self._threshold_mask(tone_vals, cfg)
        xs, ys, norm_vals = xs[valid], ys[valid], norm_vals[valid]
        if xs.size == 0:
            return [], 1

        weights = self._norm_to_weights(norm_vals, cfg)
        diams = self._weights_to_diameters(weights, cfg)
        rs = diams * 0.5

        keep = (diams >= cfg.min_d - 1e-9) & self._bounds_mask(xs, ys, rs, cfg)
        return self._build_holes_from_arrays(xs[keep], ys[keep], rs[keep], cfg), 1

    def _lattice_origin(self, sx: float, sy: float, cfg: SolverConfig) -> tuple[float, float]:
        """Compute symmetric panel-centered lattice anchor when center_grid is enabled."""
        if not cfg.center_grid:
            return 0.0, 0.0
        cx = cfg.physical_width * 0.5
        cy = cfg.physical_height * 0.5
        if abs(cfg.grid_rotation_degrees) < 1e-6:
            usable_w = max(0.0, cfg.physical_width - 2.0 * cfg.border_distance - cfg.max_d)
            usable_h = max(0.0, cfg.physical_height - 2.0 * cfg.border_distance - cfg.max_d)
            nx = int(math.floor(usable_w / sx)) + 1 if usable_w >= 0 else 1
            ny = int(math.floor(usable_h / sy)) + 1 if usable_h >= 0 else 1
            # Shift by half-step when count is even so grid stays perfectly centered
            ox = cx - (0.5 * sx if nx % 2 == 0 else 0.0)
            oy = cy - (0.5 * sy if ny % 2 == 0 else 0.0)
            return ox, oy
        return cx, cy

    # -----------------------------------------------------------------------
    # 2. Hexagonal Grid Solver (Vectorized + Optional Hex Error Diffusion)
    # -----------------------------------------------------------------------

    def _solve_hexagonal_grid(
        self,
        sampled_field: np.ndarray,
        norm_field: np.ndarray,
        cfg: SolverConfig,
        cancel_event: threading.Event | None,
    ) -> tuple[list[dict[str, Any]], int]:
        vx = max(cfg.horizontal_spacing, 1e-4)
        vy = vx * math.sqrt(3.0) * 0.5

        theta = math.radians(cfg.grid_rotation_degrees)
        origin_x, origin_y = self._lattice_origin(vx, vy, cfg)

        # Orthogonal bounding basis for index discovery; row half-step offset applied below
        basis = np.array([[vx, 0.0], [0.0, vy]], dtype=np.float64)
        i_min, i_max, j_min, j_max = self._compute_rotated_lattice_bounds(
            basis, origin_x, origin_y, theta, cfg
        )
        i_min -= 1
        i_max += 1

        ii = np.arange(i_min, i_max + 1, dtype=np.float64)
        jj = np.arange(j_min, j_max + 1, dtype=np.float64)
        I, J = np.meshgrid(ii, jj)
        row_offset = np.where((J.astype(np.int64) % 2) != 0, 0.5, 0.0)
        grid_x = (I + row_offset) * vx
        grid_y = J * vy

        cos_t, sin_t = math.cos(theta), math.sin(theta)
        X = origin_x + grid_x * cos_t - grid_y * sin_t
        Y = origin_y + grid_x * sin_t + grid_y * cos_t

        in_panel = (X >= 0.0) & (X <= cfg.physical_width) & (Y >= 0.0) & (Y <= cfg.physical_height)

        if cfg.solver_mode == "Error-Diffused":
            return self._diffuse_2d_grid(
                X,
                Y,
                in_panel,
                sampled_field,
                norm_field,
                cfg,
                is_hex=True,
                j_min=j_min,
                cancel_event=cancel_event,
            )

        xs = X[in_panel]
        ys = Y[in_panel]
        if xs.size == 0:
            return [], 1

        tone_vals = self._sample_field(
            sampled_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        norm_vals = self._sample_field(
            norm_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )

        valid = self._threshold_mask(tone_vals, cfg)
        xs, ys, norm_vals = xs[valid], ys[valid], norm_vals[valid]
        if xs.size == 0:
            return [], 1

        weights = self._norm_to_weights(norm_vals, cfg)
        diams = self._weights_to_diameters(weights, cfg)
        rs = diams * 0.5

        keep = (diams >= cfg.min_d - 1e-9) & self._bounds_mask(xs, ys, rs, cfg)
        return self._build_holes_from_arrays(xs[keep], ys[keep], rs[keep], cfg), 1

    def _diffuse_2d_grid(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        in_panel: np.ndarray,
        sampled_field: np.ndarray,
        norm_field: np.ndarray,
        cfg: SolverConfig,
        *,
        is_hex: bool,
        j_min: int = 0,
        cancel_event: threading.Event | None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Serpentine 2D error-diffusion solver in physical open-area space (0..max_d^2).

        Accurately reproduces both continuous highlights below min_d^2 (via sparse dropout)
        and discrete CNC punch die tables by diffusing residual open-area error to neighbors.
        """
        nrows, ncols = X.shape
        allowed = self._threshold_mask(
            self._sample_field(
                sampled_field, X, Y, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
            ),
            cfg,
        )
        norm_vals = self._sample_field(
            norm_field, X, Y, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        target_a = self._norm_to_weights(norm_vals, cfg)

        d_max2 = max(cfg.max_d ** 2, 1e-12)
        min_a = (cfg.min_d ** 2) / d_max2

        tools_with_zero: np.ndarray | None = None
        tool_areas: np.ndarray | None = None
        tools = self._effective_dies(cfg)
        if tools is not None:
            tools_with_zero = np.concatenate(([0.0], tools))
            tool_areas = (tools_with_zero ** 2) / d_max2

        err_buf = np.zeros((nrows, ncols), dtype=np.float64)
        out_x: list[float] = []
        out_y: list[float] = []
        out_r: list[float] = []

        for r in range(nrows):
            if cancel_event is not None and (r & 15) == 0 and cancel_event.is_set():
                return [], 1
            serpentine = (r % 2) == 1
            col_iter = range(ncols - 1, -1, -1) if serpentine else range(ncols)
            step = -1 if serpentine else 1
            row_is_odd = ((j_min + r) % 2) != 0

            for c in col_iter:
                if not in_panel[r, c] or not allowed[r, c]:
                    continue

                desired = target_a[r, c] + err_buf[r, c]
                if tools_with_zero is not None and tool_areas is not None:
                    idx = int(np.argmin(np.abs(tool_areas - desired)))
                    chosen_d = float(tools_with_zero[idx])
                    achieved = float(tool_areas[idx])
                else:
                    if desired >= min_a:
                        achieved = min(1.0, desired)
                        chosen_d = cfg.max_d * math.sqrt(achieved)
                    elif desired >= 0.5 * min_a:
                        chosen_d = cfg.min_d
                        achieved = min_a
                    else:
                        chosen_d = 0.0
                        achieved = 0.0

                residual = desired - achieved

                # Diffuse residual to unvisited forward neighbors
                if abs(residual) > 1e-9:
                    nc = c + step
                    if is_hex:
                        if 0 <= nc < ncols:
                            err_buf[r, nc] += residual * (6.0 / 16.0)
                        if r + 1 < nrows:
                            c_low_left = c if row_is_odd else (c - 1)
                            c_low_right = (c + 1) if row_is_odd else c
                            if 0 <= c_low_left < ncols:
                                err_buf[r + 1, c_low_left] += residual * (5.0 / 16.0)
                            if 0 <= c_low_right < ncols:
                                err_buf[r + 1, c_low_right] += residual * (5.0 / 16.0)
                    else:
                        if 0 <= nc < ncols:
                            err_buf[r, nc] += residual * (7.0 / 16.0)
                        if r + 1 < nrows:
                            if 0 <= c - step < ncols:
                                err_buf[r + 1, c - step] += residual * (3.0 / 16.0)
                            err_buf[r + 1, c] += residual * (5.0 / 16.0)
                            if 0 <= nc < ncols:
                                err_buf[r + 1, nc] += residual * (1.0 / 16.0)

                if chosen_d >= cfg.min_d - 1e-9:
                    out_x.append(float(X[r, c]))
                    out_y.append(float(Y[r, c]))
                    out_r.append(chosen_d * 0.5)

        if not out_x:
            return [], 1
        xs = np.array(out_x, dtype=np.float64)
        ys = np.array(out_y, dtype=np.float64)
        rs = np.array(out_r, dtype=np.float64)
        keep = self._bounds_mask(xs, ys, rs, cfg)
        return self._build_holes_from_arrays(xs[keep], ys[keep], rs[keep], cfg), 1

    # -----------------------------------------------------------------------
    # 3. Polar Grid Solver (Exact Chord Distance + Center Hole + Custom Shapes)
    # -----------------------------------------------------------------------

    def _solve_polar_grid(
        self,
        sampled_field: np.ndarray,
        norm_field: np.ndarray,
        cfg: SolverConfig,
        cancel_event: threading.Event | None,
    ) -> tuple[list[dict[str, Any]], int]:
        cx = cfg.physical_width * cfg.polar_center_x
        cy = cfg.physical_height * cfg.polar_center_y
        grid_rot_rad = math.radians(cfg.grid_rotation_degrees)

        corners = [
            (0.0, 0.0),
            (cfg.physical_width, 0.0),
            (cfg.physical_width, cfg.physical_height),
            (0.0, cfg.physical_height),
        ]
        max_radius = max(math.hypot(x - cx, y - cy) for x, y in corners)
        min_pitch = max(cfg.max_d + cfg.min_gap, 1e-4)

        if cfg.num_rings > 0:
            ring_spacing = max(max_radius / cfg.num_rings, min_pitch)
            actual_rings = min(cfg.num_rings, int(math.floor(max_radius / ring_spacing)))
        else:
            ring_spacing = min_pitch
            actual_rings = int(math.floor(max_radius / ring_spacing))

        if cfg.angular_steps > 0:
            estimated = actual_rings * cfg.angular_steps + 1.0
        else:
            estimated = math.pi * (actual_rings * ring_spacing) ** 2 / (min_pitch * ring_spacing)
        if estimated > self.limits.max_grid_candidates:
            raise ResourceLimitError(
                f"Polar candidate count (~{int(estimated):,}) exceeds safety limit "
                f"({self.limits.max_grid_candidates:,}). Increase hole spacing or reduce panel size."
            )

        xs_list: list[np.ndarray] = []
        ys_list: list[np.ndarray] = []

        # Include center hole (ring 0) when inside panel
        if 0.0 <= cx <= cfg.physical_width and 0.0 <= cy <= cfg.physical_height:
            xs_list.append(np.array([cx], dtype=np.float64))
            ys_list.append(np.array([cy], dtype=np.float64))

        for ring in range(1, actual_rings + 1):
            if cancel_event is not None and cancel_event.is_set():
                return [], 1
            ring_r = ring * ring_spacing
            # Exact chord spacing: 2 * R * sin(pi / N) >= min_pitch
            ratio = min_pitch / (2.0 * ring_r)
            if ratio >= 1.0:
                max_pts = 1
            else:
                max_pts = max(1, int(math.floor(math.pi / math.asin(ratio))))
            steps = max_pts if cfg.angular_steps <= 0 else min(cfg.angular_steps, max_pts)
            if steps <= 0:
                continue

            # Stagger alternate rings by half an angular step for cleaner radial packing
            phase = (math.pi / steps) if (ring % 2 == 1 and steps > 1) else 0.0
            angles = (2.0 * math.pi * np.arange(steps, dtype=np.float64) / steps) + grid_rot_rad + phase
            rx = cx + ring_r * np.cos(angles)
            ry = cy + ring_r * np.sin(angles)

            in_panel = (
                (rx >= 0.0)
                & (rx <= cfg.physical_width)
                & (ry >= 0.0)
                & (ry <= cfg.physical_height)
            )
            if np.any(in_panel):
                xs_list.append(rx[in_panel])
                ys_list.append(ry[in_panel])

        if not xs_list:
            return [], 1

        xs = np.concatenate(xs_list)
        ys = np.concatenate(ys_list)

        tone_vals = self._sample_field(
            sampled_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        norm_vals = self._sample_field(
            norm_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        valid = self._threshold_mask(tone_vals, cfg)
        xs, ys, norm_vals = xs[valid], ys[valid], norm_vals[valid]
        if xs.size == 0:
            return [], 1

        weights = self._norm_to_weights(norm_vals, cfg)
        diams = self._weights_to_diameters(weights, cfg)
        rs = diams * 0.5
        keep = (diams >= cfg.min_d - 1e-9) & self._bounds_mask(xs, ys, rs, cfg)
        return self._build_holes_from_arrays(xs[keep], ys[keep], rs[keep], cfg), 1

    # -----------------------------------------------------------------------
    # 4. Bounded Density-Weighted Voronoi CVT Solver
    # -----------------------------------------------------------------------

    @staticmethod
    def _polygon_area_and_centroid(verts: np.ndarray) -> tuple[float, float, float]:
        """Exact Shoelace area (positive) and geometric centroid of a simple 2D polygon."""
        x = verts[:, 0]
        y = verts[:, 1]
        x_next = np.roll(x, -1)
        y_next = np.roll(y, -1)
        cross = x * y_next - x_next * y
        signed_area = 0.5 * float(np.sum(cross))
        if abs(signed_area) < 1e-12:
            return 0.0, float(np.mean(x)), float(np.mean(y))
        cx = float(np.sum((x + x_next) * cross)) / (6.0 * signed_area)
        cy = float(np.sum((y + y_next) * cross)) / (6.0 * signed_area)
        return abs(signed_area), cx, cy

    @staticmethod
    def _polygon_inradius(verts: np.ndarray, cx: float, cy: float) -> float:
        """Exact minimum perpendicular distance from (cx, cy) to all edges of a convex polygon."""
        p1 = verts
        p2 = np.roll(verts, -1, axis=0)
        edge = p2 - p1
        edge_len = np.hypot(edge[:, 0], edge[:, 1])
        valid = edge_len > 1e-12
        if not np.any(valid):
            return 0.0
        # Perpendicular distance from centroid to each edge line
        cross = np.abs(edge[valid, 0] * (cy - p1[valid, 1]) - edge[valid, 1] * (cx - p1[valid, 0]))
        dists = cross / edge_len[valid]
        return float(np.min(dists))

    @staticmethod
    def _compute_bounded_voronoi_cells(
        points: np.ndarray, left: float, right: float, top: float, bottom: float
    ) -> list[np.ndarray]:
        """Compute exact bounded convex Voronoi polygons inside [left, right] x [top, bottom].

        Mirrors seeds across all four bounding walls so every original seed has a finite,
        exact convex region bounded cleanly by the rectangle walls (zero dropped border cells).
        """
        n = points.shape[0]
        if n == 0:
            return []
        if n == 1:
            return [
                np.array(
                    [[left, top], [right, top], [right, bottom], [left, bottom]],
                    dtype=np.float64,
                )
            ]

        # Only seeds near a wall can have cells reaching it, so mirror just those first; fall
        # back to mirroring every seed if any cell comes out open or crosses a wall.
        spacing = math.sqrt(max((right - left) * (bottom - top), 1e-12) / n)
        cells = PatternSolver._mirrored_voronoi_cells(
            points, left, right, top, bottom, margin=3.0 * spacing
        )
        if cells is None:
            cells = PatternSolver._mirrored_voronoi_cells(
                points, left, right, top, bottom, margin=math.inf
            )
        return cells

    @staticmethod
    def _mirrored_voronoi_cells(
        points: np.ndarray, left: float, right: float, top: float, bottom: float, *, margin: float
    ) -> list[np.ndarray] | None:
        """Bounded cells from seeds mirrored across walls closer than ``margin``.

        Every mirrored wall becomes an exact Voronoi bisector. With a finite margin, returns
        None when any cell is unbounded or pokes outside the box (a needed mirror was skipped).
        """
        n = points.shape[0]
        partial = math.isfinite(margin)
        mirrors = [points]
        for near, mirrored in (
            (points[:, 0] - left < margin, np.column_stack([2.0 * left - points[:, 0], points[:, 1]])),
            (right - points[:, 0] < margin, np.column_stack([2.0 * right - points[:, 0], points[:, 1]])),
            (points[:, 1] - top < margin, np.column_stack([points[:, 0], 2.0 * top - points[:, 1]])),
            (bottom - points[:, 1] < margin, np.column_stack([points[:, 0], 2.0 * bottom - points[:, 1]])),
        ):
            mirrors.append(mirrored[near])
        try:
            vor = Voronoi(np.vstack(mirrors))
        except QhullError:
            if partial:
                return None
            raise

        empty = np.empty((0, 2), dtype=np.float64)
        regions = [
            vor.regions[r] if r != -1 else [] for r in vor.point_region[:n]
        ]
        valid_idx = [i for i, reg in enumerate(regions) if len(reg) >= 3 and -1 not in reg]
        if partial and len(valid_idx) < n:
            return None
        cells: list[np.ndarray] = [empty] * n
        if not valid_idx:
            return cells

        # Clip and CCW-order every cell's vertices around its mean in one vectorized pass
        counts = np.array([len(regions[i]) for i in valid_idx], dtype=np.intp)
        flat = np.fromiter(
            (v for i in valid_idx for v in regions[i]), dtype=np.intp, count=int(counts.sum())
        )
        verts = vor.vertices[flat]
        if partial:
            tol = 1e-6 * max(right - left, bottom - top, 1.0)
            if (
                verts[:, 0].min() < left - tol
                or verts[:, 0].max() > right + tol
                or verts[:, 1].min() < top - tol
                or verts[:, 1].max() > bottom + tol
            ):
                return None
        verts[:, 0] = np.clip(verts[:, 0], left, right)
        verts[:, 1] = np.clip(verts[:, 1], top, bottom)
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        cell_id = np.repeat(np.arange(counts.size), counts)
        mx = np.add.reduceat(verts[:, 0], starts) / counts
        my = np.add.reduceat(verts[:, 1], starts) / counts
        angles = np.arctan2(verts[:, 1] - my[cell_id], verts[:, 0] - mx[cell_id])
        verts = verts[np.lexsort((angles, cell_id))]
        for i, cell in zip(valid_idx, np.split(verts, starts[1:])):
            cells[i] = cell
        return cells

    @staticmethod
    def _cells_area_and_centroid(
        cells: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized ``_polygon_area_and_centroid`` for many polygons (fewer than 3 vertices -> 0)."""
        n = len(cells)
        area = np.zeros(n)
        cx = np.zeros(n)
        cy = np.zeros(n)
        counts = np.array([c.shape[0] for c in cells], dtype=np.intp)
        ok = np.flatnonzero(counts >= 3)
        if ok.size == 0:
            return area, cx, cy

        cnt = counts[ok]
        verts = np.concatenate([cells[i] for i in ok])
        starts = np.concatenate(([0], np.cumsum(cnt)[:-1]))
        nxt = np.arange(verts.shape[0]) + 1
        nxt[starts + cnt - 1] = starts
        x, y = verts[:, 0], verts[:, 1]
        xn, yn = x[nxt], y[nxt]
        cross = x * yn - xn * y
        signed = 0.5 * np.add.reduceat(cross, starts)
        good = np.abs(signed) >= 1e-12
        safe = np.where(good, signed, 1.0)
        area[ok] = np.where(good, np.abs(signed), 0.0)
        cx[ok] = np.where(
            good, np.add.reduceat((x + xn) * cross, starts) / (6.0 * safe), np.add.reduceat(x, starts) / cnt
        )
        cy[ok] = np.where(
            good, np.add.reduceat((y + yn) * cross, starts) / (6.0 * safe), np.add.reduceat(y, starts) / cnt
        )
        return area, cx, cy

    def _importance_seed_points(
        self,
        n_seeds: int,
        left: float,
        right: float,
        top: float,
        bottom: float,
        norm_field: np.ndarray,
        cfg: SolverConfig,
        rng: np.random.Generator,
        *,
        density_bias: float = 0.0,
    ) -> np.ndarray:
        """Generate jittered low-discrepancy or importance-weighted initial seed points."""
        w = right - left
        h = bottom - top
        if n_seeds <= 0 or w <= 0 or h <= 0:
            return np.empty((0, 2), dtype=np.float64)

        if density_bias <= 0.0:
            # Stratified jittered grid avoids Poisson clumping right from iteration 0
            aspect = w / h
            nx = max(1, int(round(math.sqrt(n_seeds * aspect))))
            ny = max(1, int(math.ceil(n_seeds / nx)))
            gx = (np.arange(nx, dtype=np.float64) + 0.5) / nx
            gy = (np.arange(ny, dtype=np.float64) + 0.5) / ny
            XX, YY = np.meshgrid(gx, gy)
            pts = np.column_stack([XX.ravel(), YY.ravel()])
            if pts.shape[0] > n_seeds:
                keep_idx = rng.choice(pts.shape[0], size=n_seeds, replace=False)
                pts = pts[keep_idx]
            jitter = rng.uniform(-0.38, 0.38, size=pts.shape)
            pts[:, 0] = np.clip(pts[:, 0] + jitter[:, 0] / nx, 1e-4, 1.0 - 1e-4)
            pts[:, 1] = np.clip(pts[:, 1] + jitter[:, 1] / ny, 1e-4, 1.0 - 1e-4)
            pts[:, 0] = left + pts[:, 0] * w
            pts[:, 1] = top + pts[:, 1] * h
            return pts

        # Importance-weighted CDF sampling from tone field (downsampled to <= 256x256 for speed)
        fh, fw = norm_field.shape
        ds_w = min(fw, 256)
        ds_h = min(fh, 256)
        if ds_w != fw or ds_h != fh:
            idx_x = np.linspace(0, fw - 1, ds_w).astype(np.intp)
            idx_y = np.linspace(0, fh - 1, ds_h).astype(np.intp)
            sub_norm = norm_field[np.ix_(idx_y, idx_x)]
        else:
            sub_norm = norm_field

        tone_w = self._norm_to_weights(sub_norm, cfg)
        pdf = (1.0 - density_bias) + density_bias * np.power(tone_w, 1.5)
        pdf = np.maximum(pdf, 1e-4)
        flat_pdf = pdf.ravel()
        probs = flat_pdf / float(np.sum(flat_pdf))

        chosen = rng.choice(flat_pdf.size, size=n_seeds, replace=True, p=probs)
        cy = (chosen // ds_w).astype(np.float64) + rng.uniform(0.05, 0.95, size=n_seeds)
        cx = (chosen % ds_w).astype(np.float64) + rng.uniform(0.05, 0.95, size=n_seeds)
        px = left + np.clip(cx / ds_w, 1e-4, 1.0 - 1e-4) * w
        py = top + np.clip(cy / ds_h, 1e-4, 1.0 - 1e-4) * h
        return np.column_stack([px, py])

    def _solve_voronoi_grid(
        self,
        sampled_field: np.ndarray,
        norm_field: np.ndarray,
        cfg: SolverConfig,
        cancel_event: threading.Event | None,
    ) -> tuple[list[dict[str, Any]], int]:
        left = cfg.border_distance
        top = cfg.border_distance
        right = cfg.physical_width - cfg.border_distance
        bottom = cfg.physical_height - cfg.border_distance
        if right <= left + 1e-6 or bottom <= top + 1e-6:
            return [], 0

        rng = np.random.default_rng(cfg.random_seed)
        density_bias = 0.65 if cfg.solver_mode == "Relaxed (Lloyd/Force)" else 0.0
        n_seeds = self._seed_count(cfg, right - left, bottom - top)
        points = self._importance_seed_points(
            n_seeds, left, right, top, bottom, norm_field, cfg, rng, density_bias=density_bias
        )
        if points.shape[0] == 0:
            return [], 0

        # Lloyd CVT relaxation passes
        n_iters = cfg.lloyd_iterations
        eps_x = min(1e-4, (right - left) * 1e-4)
        eps_y = min(1e-4, (bottom - top) * 1e-4)

        cells: list[np.ndarray] = []
        completed_iters = 0
        for it in range(n_iters + 1):
            if cancel_event is not None and cancel_event.is_set():
                return [], completed_iters
            cells = self._compute_bounded_voronoi_cells(points, left, right, top, bottom)
            completed_iters = it + 1
            if it == n_iters:
                break
            new_pts = points.copy()
            areas, cxs, cys = self._cells_area_and_centroid(cells)
            moved = areas > 1e-12
            new_pts[moved, 0] = np.clip(cxs[moved], left + eps_x, right - eps_x)
            new_pts[moved, 1] = np.clip(cys[moved], top + eps_y, bottom - eps_y)
            # Stop early if converged
            max_move = float(np.max(np.hypot(new_pts[:, 0] - points[:, 0], new_pts[:, 1] - points[:, 1])))
            points = new_pts
            if max_move < 1e-4 * max(right - left, bottom - top):
                cells = self._compute_bounded_voronoi_cells(points, left, right, top, bottom)
                break

        # Vectorized sampling at all valid Voronoi cell centroids
        areas, all_cx, all_cy = self._cells_area_and_centroid(cells)
        keep_cells = np.flatnonzero(areas > 1e-12)
        if keep_cells.size == 0:
            return [], completed_iters

        cxs = all_cx[keep_cells]
        cys = all_cy[keep_cells]
        valid_cells = [(cells[i], float(all_cx[i]), float(all_cy[i])) for i in keep_cells]
        allowed = self._threshold_mask(
            self._sample_field(
                sampled_field, cxs, cys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
            ),
            cfg,
        )
        norm_vals = self._sample_field(
            norm_field, cxs, cys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        weights = self._norm_to_weights(norm_vals, cfg)

        holes: list[dict[str, Any]] = []
        half_gap = cfg.min_gap * 0.5 if cfg.enforce_min_gap else 0.0
        min_r = cfg.min_d * 0.5
        max_r = cfg.max_d * 0.5

        for (verts, cx, cy), is_allowed, w in zip(valid_cells, allowed, weights):
            if not is_allowed:
                continue

            # Exact edge-inradius guarantees adjacent scaled cells keep >= min_gap web thickness
            inradius = self._polygon_inradius(verts, cx, cy)
            if inradius <= half_gap + 1e-9:
                continue

            max_gap_scale = (inradius - half_gap) / inradius
            vertex_dists = np.hypot(verts[:, 0] - cx, verts[:, 1] - cy)
            mean_vdist = float(np.mean(vertex_dists))
            if mean_vdist <= 1e-9:
                continue

            max_diam_scale = max_r / mean_vdist
            # Fit the configured scale range inside what this cell can hold, keeping its
            # min/max ratio, so tone still varies when the cell caps the largest hole.
            hi = min(cfg.voronoi_max_scale, max_gap_scale, max_diam_scale)
            if hi <= 0.0:
                continue
            lo = min(cfg.voronoi_min_scale, hi * cfg.voronoi_min_scale / cfg.voronoi_max_scale)
            if cfg.area_proportional:
                final_scale = math.sqrt(max(0.0, lo * lo + float(w) * (hi * hi - lo * lo)))
            else:
                final_scale = lo + float(w) * (hi - lo)
            if final_scale <= 0.0:
                continue

            actual_radius = mean_vdist * final_scale
            if actual_radius < min_r:
                needed_scale = min_r / mean_vdist
                if needed_scale <= max_gap_scale + 1e-9:
                    final_scale = needed_scale
                    actual_radius = min_r
                else:
                    continue

            scaled = np.empty_like(verts)
            scaled[:, 0] = cx + (verts[:, 0] - cx) * final_scale
            scaled[:, 1] = cy + (verts[:, 1] - cy) * final_scale
            scaled[:, 0] = np.clip(scaled[:, 0], left, right)
            scaled[:, 1] = np.clip(scaled[:, 1], top, bottom)

            holes.append(
                {
                    "x": cx,
                    "y": cy,
                    "radius": float(actual_radius),
                    "shape_type": "VoronoiCell",
                    "vertices": scaled.tolist(),
                    "num_sides": int(scaled.shape[0]),
                    "rotation_angle": 0.0,
                    "wall_clearance": float(inradius * (1.0 - final_scale)),
                }
            )

        return holes, completed_iters

    # -----------------------------------------------------------------------
    # 5. Moiré Interference Grid Solver (Vectorized, Rotated, Safe)
    # -----------------------------------------------------------------------

    def _solve_moire_grid(
        self,
        sampled_field: np.ndarray,
        norm_field: np.ndarray,
        cfg: SolverConfig,
        cancel_event: threading.Event | None,
    ) -> tuple[list[dict[str, Any]], int]:
        spacing = cfg.cellsize if cfg.cellsize else max(cfg.max_d + cfg.min_gap, 0.1)
        theta = math.radians(cfg.grid_rotation_degrees)
        origin_x, origin_y = self._lattice_origin(spacing, spacing, cfg)
        basis = np.array([[spacing, 0.0], [0.0, spacing]], dtype=np.float64)
        i_min, i_max, j_min, j_max = self._compute_rotated_lattice_bounds(
            basis, origin_x, origin_y, theta, cfg
        )

        ii = np.arange(i_min, i_max + 1, dtype=np.float64)
        jj = np.arange(j_min, j_max + 1, dtype=np.float64)
        I, J = np.meshgrid(ii, jj)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        X = origin_x + (I * spacing) * cos_t - (J * spacing) * sin_t
        Y = origin_y + (I * spacing) * sin_t + (J * spacing) * cos_t

        in_panel = (X >= 0.0) & (X <= cfg.physical_width) & (Y >= 0.0) & (Y <= cfg.physical_height)
        xs = X[in_panel]
        ys = Y[in_panel]
        if xs.size == 0:
            return [], 1

        # Evaluate analytical Moiré interference directly at exact hole coordinates (zero raster aliasing!)
        ref_len = max(min(cfg.physical_width, cfg.physical_height), 1e-4)
        cx = cfg.physical_width * 0.5
        cy = cfg.physical_height * 0.5
        dx = xs - cx
        dy = ys - cy

        a1 = math.radians(cfg.moire_angle1)
        a2 = math.radians(cfg.moire_angle2)
        x1 = dx * math.cos(a1) + dy * math.sin(a1)
        y1 = -dx * math.sin(a1) + dy * math.cos(a1)
        p1 = np.sin(2.0 * math.pi * cfg.moire_frequency1 * x1 / ref_len) * np.sin(
            2.0 * math.pi * cfg.moire_frequency1 * y1 / ref_len
        )

        x2 = dx * math.cos(a2) + dy * math.sin(a2)
        y2 = -dx * math.sin(a2) + dy * math.cos(a2)
        p2 = np.sin(2.0 * math.pi * cfg.moire_frequency2 * x2 / ref_len) * np.sin(
            2.0 * math.pi * cfg.moire_frequency2 * y2 / ref_len
        )

        if cfg.moire_blend_mode == "Multiply":
            moire = p1 * p2
        elif cfg.moire_blend_mode == "Add":
            moire = 0.5 * (p1 + p2)
        elif cfg.moire_blend_mode == "Minimum":
            moire = np.minimum(p1, p2)
        elif cfg.moire_blend_mode == "Maximum":
            moire = np.maximum(p1, p2)
        else:
            moire = p1 * p2

        m_min = float(np.min(moire))
        m_max = float(np.max(moire))
        if m_max - m_min > 1e-12:
            moire_norm = (moire - m_min) / (m_max - m_min)
        else:
            moire_norm = np.full_like(moire, 0.5)

        tone_vals = self._sample_field(
            sampled_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        norm_vals = self._sample_field(
            norm_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        valid = self._threshold_mask(tone_vals, cfg)
        xs, ys, norm_vals, moire_norm = xs[valid], ys[valid], norm_vals[valid], moire_norm[valid]
        if xs.size == 0:
            return [], 1

        img_w = self._norm_to_weights(norm_vals, cfg)
        combined_w = np.clip(img_w * moire_norm, 0.0, 1.0)
        diams = self._weights_to_diameters(combined_w, cfg)
        rs = diams * 0.5
        keep = (diams >= cfg.min_d - 1e-9) & self._bounds_mask(xs, ys, rs, cfg)
        return self._build_holes_from_arrays(xs[keep], ys[keep], rs[keep], cfg), 1

    # -----------------------------------------------------------------------
    # 6. NEW: Adaptive Stipple (Blue-Noise Importance + Lloyd CVT + Force Solver)
    # -----------------------------------------------------------------------

    def _solve_adaptive_stipple(
        self,
        sampled_field: np.ndarray,
        norm_field: np.ndarray,
        cfg: SolverConfig,
        cancel_event: threading.Event | None,
    ) -> tuple[list[dict[str, Any]], int]:
        left = cfg.border_distance + cfg.min_d * 0.5
        top = cfg.border_distance + cfg.min_d * 0.5
        right = cfg.physical_width - cfg.border_distance - cfg.min_d * 0.5
        bottom = cfg.physical_height - cfg.border_distance - cfg.min_d * 0.5
        if right <= left + 1e-6 or bottom <= top + 1e-6:
            return [], 0

        rng = np.random.default_rng(cfg.random_seed)
        # Bound seed count so panel isn't impossibly overpacked
        max_packable = max(
            10,
            int(((right - left) * (bottom - top)) / max((cfg.min_d + cfg.min_gap) ** 2, 1e-4)),
        )
        n_seeds = min(
            self._seed_count(cfg, right - left, bottom - top, auto_fill=_STIPPLE_AUTO_FILL),
            max_packable,
            self.limits.max_voronoi_seeds,
        )

        points = self._importance_seed_points(
            n_seeds, left, right, top, bottom, norm_field, cfg, rng, density_bias=0.78
        )
        if points.shape[0] == 0:
            return [], 0

        # Weighted Lloyd relaxation pushes seeds into uniform local blue-noise distribution
        n_iters = max(2, cfg.lloyd_iterations)
        eps_x = min(1e-4, (right - left) * 1e-4)
        eps_y = min(1e-4, (bottom - top) * 1e-4)
        completed_iters = 0

        for it in range(n_iters):
            if cancel_event is not None and cancel_event.is_set():
                return [], completed_iters
            cells = self._compute_bounded_voronoi_cells(points, left, right, top, bottom)
            completed_iters = it + 1
            new_pts = points.copy()
            areas, cxs, cys = self._cells_area_and_centroid(cells)
            moved = areas > 1e-12
            # Smooth relaxation step preserves importance density while eliminating clumps
            new_pts[moved, 0] = np.clip(
                0.35 * points[moved, 0] + 0.65 * cxs[moved], left + eps_x, right - eps_x
            )
            new_pts[moved, 1] = np.clip(
                0.35 * points[moved, 1] + 0.65 * cys[moved], top + eps_y, bottom - eps_y
            )
            points = new_pts

        xs = points[:, 0]
        ys = points[:, 1]
        tone_vals = self._sample_field(
            sampled_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        norm_vals = self._sample_field(
            norm_field, xs, ys, cfg.physical_width, cfg.physical_height, cfg.sampling_mode
        )
        valid = self._threshold_mask(tone_vals, cfg)
        xs, ys, norm_vals = xs[valid], ys[valid], norm_vals[valid]
        if xs.size == 0:
            return [], completed_iters

        weights = self._norm_to_weights(norm_vals, cfg)
        diams = self._weights_to_diameters(weights, cfg)
        rs = diams * 0.5
        keep = (diams >= cfg.min_d - 1e-9) & self._bounds_mask(xs, ys, rs, cfg)
        return self._build_holes_from_arrays(xs[keep], ys[keep], rs[keep], cfg), completed_iters

    # -----------------------------------------------------------------------
    # Global KD-Tree Collision & Min-Gap Constraint Solver
    # -----------------------------------------------------------------------

    def _resolve_min_gap_constraints(
        self,
        holes: list[dict[str, Any]],
        cfg: SolverConfig,
        *,
        strategy: str = "Shrink",
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Guarantee dist(i, j) >= r_i + r_j + min_gap across ALL hole pairs via cKDTree."""
        n = len(holes)
        if n <= 1:
            return holes, 0

        xs = np.array([h["x"] for h in holes], dtype=np.float64)
        ys = np.array([h["y"] for h in holes], dtype=np.float64)
        rs = np.array([h["radius"] for h in holes], dtype=np.float64)
        alive = np.ones(n, dtype=bool)
        min_r = cfg.min_d * 0.5
        min_gap = cfg.min_gap
        tol = 1e-7
        iters = 0
        dies = self._effective_dies(cfg)
        die_radii = dies * 0.5 if dies is not None else None

        # Step 1: Optional repulsive force relaxation to separate overlapping centers cleanly
        if strategy == "Relax":
            for _ in range(12):
                if cancel_event is not None and cancel_event.is_set():
                    break
                active_idx = np.flatnonzero(alive)
                if active_idx.size <= 1:
                    break
                coords = np.column_stack([xs[active_idx], ys[active_idx]])
                max_r_now = float(np.max(rs[active_idx]))
                tree = cKDTree(coords)
                pairs = tree.query_pairs(r=2.0 * max_r_now + min_gap, output_type="ndarray")
                if pairs.size == 0:
                    break

                i_loc = pairs[:, 0]
                j_loc = pairs[:, 1]
                dx = coords[j_loc, 0] - coords[i_loc, 0]
                dy = coords[j_loc, 1] - coords[i_loc, 1]
                dist = np.hypot(dx, dy)
                req = rs[active_idx[i_loc]] + rs[active_idx[j_loc]] + min_gap
                conflict = dist < (req - tol)
                if not np.any(conflict):
                    break

                iters += 1
                ci = i_loc[conflict]
                cj = j_loc[conflict]
                cdx = dx[conflict]
                cdy = dy[conflict]
                cdist = dist[conflict]
                ov = req[conflict] - cdist

                # Handle exact coincident points deterministically
                zero_mask = cdist < 1e-9
                ux = np.where(zero_mask, 1.0, cdx / np.where(zero_mask, 1.0, cdist))
                uy = np.where(zero_mask, 0.0, cdy / np.where(zero_mask, 1.0, cdist))

                push_x = np.zeros(active_idx.size, dtype=np.float64)
                push_y = np.zeros(active_idx.size, dtype=np.float64)
                step_x = 0.52 * ov * ux
                step_y = 0.52 * ov * uy
                np.add.at(push_x, ci, -step_x)
                np.add.at(push_y, ci, -step_y)
                np.add.at(push_x, cj, step_x)
                np.add.at(push_y, cj, step_y)

                # Cap displacement per pass for stability
                mag = np.hypot(push_x, push_y)
                cap = max(cfg.max_d * 0.5, 1e-3)
                scale_p = np.where(mag > cap, cap / np.where(mag > 0, mag, 1.0), 1.0)
                new_x = coords[:, 0] + push_x * scale_p
                new_y = coords[:, 1] + push_y * scale_p

                if cfg.include_partial:
                    new_x = np.clip(new_x, 0.0, cfg.physical_width)
                    new_y = np.clip(new_y, 0.0, cfg.physical_height)
                else:
                    pad_r = rs[active_idx] + cfg.border_distance
                    lo_x = np.minimum(pad_r, cfg.physical_width * 0.5)
                    hi_x = np.maximum(cfg.physical_width - pad_r, cfg.physical_width * 0.5)
                    lo_y = np.minimum(pad_r, cfg.physical_height * 0.5)
                    hi_y = np.maximum(cfg.physical_height - pad_r, cfg.physical_height * 0.5)
                    new_x = np.clip(new_x, lo_x, hi_x)
                    new_y = np.clip(new_y, lo_y, hi_y)

                xs[active_idx] = new_x
                ys[active_idx] = new_y

        # Step 2: Shrink or Prune any remaining conflicts so 0 overlaps is strictly guaranteed
        if strategy == "Prune":
            active_idx = np.flatnonzero(alive)
            if active_idx.size > 1:
                order = active_idx[np.argsort(-rs[active_idx])]
                coords = np.column_stack([xs, ys])
                max_r_now = float(np.max(rs[active_idx]))
                tree = cKDTree(coords)
                neighbors_list = tree.query_ball_point(coords, r=2.0 * max_r_now + min_gap)
                accepted = np.zeros(n, dtype=bool)
                for idx in order:
                    conflict_found = False
                    for nb in neighbors_list[idx]:
                        if accepted[nb]:
                            d = math.hypot(xs[idx] - xs[nb], ys[idx] - ys[nb])
                            if d < rs[idx] + rs[nb] + min_gap - tol:
                                conflict_found = True
                                break
                    if not conflict_found:
                        accepted[idx] = True
                alive = accepted
                iters += 1
        else:
            # Proportional shrink + fallback greedy prune when center-to-center < min_d + min_gap
            for _ in range(10):
                active_idx = np.flatnonzero(alive)
                if active_idx.size <= 1:
                    break
                coords = np.column_stack([xs[active_idx], ys[active_idx]])
                max_r_now = float(np.max(rs[active_idx]))
                tree = cKDTree(coords)
                pairs = tree.query_pairs(r=2.0 * max_r_now + min_gap, output_type="ndarray")
                if pairs.size == 0:
                    break

                i_loc = pairs[:, 0]
                j_loc = pairs[:, 1]
                dx = coords[j_loc, 0] - coords[i_loc, 0]
                dy = coords[j_loc, 1] - coords[i_loc, 1]
                dist = np.hypot(dx, dy)
                ri = rs[active_idx[i_loc]]
                rj = rs[active_idx[j_loc]]
                req = ri + rj + min_gap
                conflict = dist < (req - tol)
                if not np.any(conflict):
                    break

                iters += 1
                ci = active_idx[i_loc[conflict]]
                cj = active_idx[j_loc[conflict]]
                cdist = dist[conflict]
                cri = ri[conflict]
                crj = rj[conflict]

                # First prune pairs whose centers are closer than 2*min_r + min_gap (unshrinkable)
                unshrinkable = cdist < (2.0 * min_r + min_gap - tol)
                if np.any(unshrinkable):
                    for a, b in zip(ci[unshrinkable], cj[unshrinkable]):
                        if alive[a] and alive[b]:
                            # Drop the smaller hole (deterministic tie-break on index)
                            if rs[a] >= rs[b]:
                                alive[b] = False
                            else:
                                alive[a] = False

                # Shrink remaining shrinkable pairs proportionally
                shrinkable = ~unshrinkable
                if np.any(shrinkable):
                    sci = ci[shrinkable]
                    scj = cj[shrinkable]
                    sdist = cdist[shrinkable]
                    sri = cri[shrinkable]
                    srj = crj[shrinkable]
                    avail = np.maximum(0.0, sdist - min_gap)
                    rsum = np.maximum(sri + srj, 1e-12)
                    new_ri = avail * (sri / rsum)
                    new_rj = avail * (srj / rsum)
                    np.minimum.at(rs, sci, new_ri)
                    np.minimum.at(rs, scj, new_rj)
                    if die_radii is not None:
                        # A shrunk hole must still match a real punch: snap down to a die or drop it.
                        pick = np.searchsorted(die_radii, rs + 1e-9, side="right") - 1
                        alive[pick < 0] = False
                        rs = np.where(pick >= 0, die_radii[np.maximum(pick, 0)], rs)
                    # Drop any hole forced below min_r
                    alive[rs < min_r - 1e-7] = False

        # Re-enforce panel bounds after any movement
        active_idx = np.flatnonzero(alive)
        if active_idx.size == 0:
            return [], iters
        bounds_ok = self._bounds_mask(xs[active_idx], ys[active_idx], rs[active_idx], cfg)
        final_idx = active_idx[bounds_ok]

        updated: list[dict[str, Any]] = []
        for idx in final_idx:
            h = dict(holes[int(idx)])
            h["x"] = float(xs[idx])
            h["y"] = float(ys[idx])
            h["radius"] = float(rs[idx])
            if h.get("shape_type") == "CustomPath":
                h["scale_factor"] = float(rs[idx])
            updated.append(h)
        return updated, iters

    # -----------------------------------------------------------------------
    # Engineering & Quality Metrics
    # -----------------------------------------------------------------------

    @staticmethod
    def _unit_shape(
        hole: dict[str, Any], cache: dict[int, tuple[float, float] | None]
    ) -> tuple[float, float] | None:
        """(area, perimeter) of a hole's unit-normalized custom shape; scale by r^2 and r."""
        custom = hole.get("custom_shape_data")
        key = id(custom)
        if key not in cache:
            cache[key] = None
            pts = custom.get("points") if isinstance(custom, dict) else None
            if not pts and isinstance(custom, dict) and custom.get("type") == "path" and custom.get("d"):
                try:
                    pts = sample_svg_path_to_polygon(custom["d"])
                except HolioError:
                    pts = None
            if pts and len(pts) >= 3:
                verts = np.asarray(pts, dtype=np.float64)
                area, _, _ = PatternSolver._polygon_area_and_centroid(verts)
                edges = np.roll(verts, -1, axis=0) - verts
                cache[key] = (area, float(np.sum(np.hypot(edges[:, 0], edges[:, 1]))))
        return cache[key]

    def _compute_metrics(
        self,
        holes: list[dict[str, Any]],
        norm_field: np.ndarray,
        cfg: SolverConfig,
        elapsed_ms: float,
        solver_iterations: int,
        clipped_by_limit: bool,
    ) -> SolverMetrics:
        n = len(holes)
        if n == 0:
            return SolverMetrics(
                hole_count=0,
                solve_time_ms=elapsed_ms,
                solver_iterations=solver_iterations,
                clipped_by_limit=clipped_by_limit,
            )

        panel_area = cfg.physical_width * cfg.physical_height
        total_area = 0.0
        total_cut = 0.0
        min_edge = float("inf")

        xs = np.empty(n, dtype=np.float64)
        ys = np.empty(n, dtype=np.float64)
        rs = np.empty(n, dtype=np.float64)
        is_voronoi_cells = True
        unit_shapes: dict[int, tuple[float, float] | None] = {}

        for i, h in enumerate(holes):
            x = float(h["x"])
            y = float(h["y"])
            r = float(h["radius"])
            xs[i], ys[i], rs[i] = x, y, r
            stype = h.get("shape_type", "Circle")
            if stype != "VoronoiCell":
                is_voronoi_cells = False

            if stype == "VoronoiCell" and h.get("vertices"):
                verts = np.asarray(h["vertices"], dtype=np.float64)
                if verts.shape[0] >= 3:
                    area, _, _ = self._polygon_area_and_centroid(verts)
                    edges = np.roll(verts, -1, axis=0) - verts
                    perim = float(np.sum(np.hypot(edges[:, 0], edges[:, 1])))
                    total_area += area
                    total_cut += perim
                    edge_c = float(
                        min(
                            np.min(verts[:, 0]),
                            cfg.physical_width - np.max(verts[:, 0]),
                            np.min(verts[:, 1]),
                            cfg.physical_height - np.max(verts[:, 1]),
                        )
                    )
                    min_edge = min(min_edge, edge_c)
                    continue
            elif stype == "Polygon":
                sides = max(3, int(h.get("num_sides") or 6))
                total_area += 0.5 * sides * (r ** 2) * math.sin(2.0 * math.pi / sides)
                total_cut += 2.0 * sides * r * math.sin(math.pi / sides)
            elif stype == "CustomPath" and (unit := self._unit_shape(h, unit_shapes)) is not None:
                total_area += unit[0] * r * r
                total_cut += unit[1] * r
            else:
                total_area += math.pi * (r ** 2)
                total_cut += 2.0 * math.pi * r

            edge_c = min(x - r, cfg.physical_width - (x + r), y - r, cfg.physical_height - (y + r))
            min_edge = min(min_edge, edge_c)

        open_area_pct = (total_area / panel_area) * 100.0 if panel_area > 0 else 0.0

        # Spatial nearest-neighbor gap & overlap audit via cKDTree
        min_gap_achieved: float | None = None
        overlap_count = 0
        if n > 1 and is_voronoi_cells:
            wall_clearances = [
                float(h["wall_clearance"]) for h in holes if "wall_clearance" in h
            ]
            if wall_clearances:
                # Adjacent Voronoi cells are separated by at least 2 * min wall clearance
                min_gap_achieved = 2.0 * min(wall_clearances)
                if min_gap_achieved < cfg.min_gap - 1e-6:
                    overlap_count = sum(1 for wc in wall_clearances if 2.0 * wc < cfg.min_gap - 1e-6)
        elif n > 1 and not is_voronoi_cells:
            coords = np.column_stack([xs, ys])
            tree = cKDTree(coords)
            # Check all potentially close pairs within 2*max_r + min_gap + margin
            max_r_now = float(np.max(rs))
            search_r = 2.0 * max_r_now + max(cfg.min_gap, 0.0) + max(cfg.horizontal_spacing, 0.5)
            # Use k=min(8, n) nearest neighbors for O(N log N) exact minimum gap even on sparse patterns
            k = min(8, n)
            dists, idxs = tree.query(coords, k=k)
            # Exclude self at column 0
            nb_dists = dists[:, 1:]
            nb_idxs = idxs[:, 1:]
            gaps = nb_dists - rs[:, None] - rs[nb_idxs]
            min_gap_achieved = float(np.min(gaps))

            # Exact overlap pair count using query_pairs
            pairs = tree.query_pairs(r=2.0 * max_r_now + cfg.min_gap, output_type="ndarray")
            if pairs.size > 0:
                p_dist = np.hypot(
                    coords[pairs[:, 0], 0] - coords[pairs[:, 1], 0],
                    coords[pairs[:, 0], 1] - coords[pairs[:, 1], 1],
                )
                req = rs[pairs[:, 0]] + rs[pairs[:, 1]] + cfg.min_gap
                overlap_count = int(np.sum(p_dist < req - 1e-6))

        # Estimate tonal RMSE on a coarse 48x48 spatial grid
        tonal_rmse = self._compute_tonal_rmse(xs, ys, rs, norm_field, cfg)

        return SolverMetrics(
            hole_count=n,
            open_area_percent=open_area_pct,
            total_cut_length=total_cut,
            min_achieved_gap=min_gap_achieved,
            min_edge_clearance=min_edge if math.isfinite(min_edge) else None,
            overlap_count=overlap_count,
            tonal_rmse=tonal_rmse,
            solve_time_ms=elapsed_ms,
            solver_iterations=solver_iterations,
            clipped_by_limit=clipped_by_limit,
        )

    def _compute_tonal_rmse(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        rs: np.ndarray,
        norm_field: np.ndarray,
        cfg: SolverConfig,
    ) -> float:
        """Compute phase-invariant RMSE between target tonal weight and achieved local open area."""
        margin = cfg.border_distance + (0.0 if cfg.include_partial else cfg.max_d * 0.5)
        x0 = margin if cfg.physical_width > 2.0 * margin + 1e-4 else 0.0
        x1 = (cfg.physical_width - margin) if x0 > 0.0 else cfg.physical_width
        y0 = margin if cfg.physical_height > 2.0 * margin + 1e-4 else 0.0
        y1 = (cfg.physical_height - margin) if y0 > 0.0 else cfg.physical_height
        span_w = max(x1 - x0, 1e-6)
        span_h = max(y1 - y0, 1e-6)

        pitch = self._estimate_pitch(cfg)
        grid_nx = max(4, min(32, int(round(span_w / max(2.5 * pitch, 1e-3)))))
        grid_ny = max(4, min(32, int(round(span_h / max(2.5 * pitch, 1e-3)))))
        cell_w = span_w / grid_nx
        cell_h = span_h / grid_ny

        in_roi = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
        if not np.any(in_roi):
            return 0.0

        ix = np.clip(((xs[in_roi] - x0) / span_w * grid_nx).astype(np.intp), 0, grid_nx - 1)
        iy = np.clip(((ys[in_roi] - y0) / span_h * grid_ny).astype(np.intp), 0, grid_ny - 1)
        hole_areas = math.pi * (rs[in_roi] ** 2)
        achieved_grid = np.zeros((grid_ny, grid_nx), dtype=np.float64)
        np.add.at(achieved_grid, (iy, ix), hole_areas)

        # Lightly smooth both maps to eliminate discrete bin-boundary phase noise
        achieved_smooth = ndimage.gaussian_filter(achieved_grid, sigma=0.8, mode="nearest")
        max_achieved = float(np.max(achieved_smooth))
        achieved_norm = (achieved_smooth / max_achieved) if max_achieved > 1e-12 else achieved_smooth

        cx = x0 + (np.arange(grid_nx, dtype=np.float64) + 0.5) * cell_w
        cy = y0 + (np.arange(grid_ny, dtype=np.float64) + 0.5) * cell_h
        CX, CY = np.meshgrid(cx, cy)
        target_norm = self._sample_field(
            norm_field, CX, CY, cfg.physical_width, cfg.physical_height, "Bilinear"
        )
        target_w = ndimage.gaussian_filter(
            self._norm_to_weights(target_norm, cfg), sigma=0.8, mode="nearest"
        )
        t_max = float(np.max(target_w))
        if t_max > 1e-12:
            target_w = target_w / t_max
        return float(np.sqrt(np.mean((achieved_norm - target_w) ** 2)))
