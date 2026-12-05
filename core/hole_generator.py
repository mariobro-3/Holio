"""
Core hole generation module for Holio.
No UI dependencies - delegates to the upgraded PatternSolver engine while
preserving full backwards compatibility with the HoleGenerator interface.
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np
from PIL import Image

from core.pattern_solver import PatternSolver, SolverConfig, SolverMetrics, SolverResult
from core.security import DEFAULT_LIMITS, HolioError, ResourceLimits


class HoleGenerator:
    """Facade over PatternSolver preserving backwards-compatible HoleGenerator API."""

    def __init__(self, limits: ResourceLimits = DEFAULT_LIMITS):
        self.limits = limits
        self.solver = PatternSolver(limits=limits)
        self.last_result: SolverResult | None = None
        self.last_metrics: SolverMetrics | None = None
        self.fill_percent_value: float = 100.0
        self.defaults = {
            "grid_type": "Square",
            "min_d": 0.1,
            "max_d": 0.5,
            "mapping_type": "Linear",
            "power_exponent": 2.0,
            "num_rings": 20,
            "angular_steps": 36,
            "polar_center_x": 0.5,
            "polar_center_y": 0.5,
            "voronoi_seeds": 2500,
            "voronoi_min_scale": 0.3,
            "voronoi_max_scale": 0.8,
            "moire_frequency1": 50,
            "moire_frequency2": 52,
            "moire_angle1": 0.0,
            "moire_angle2": 5.0,
            "moire_blend_mode": "Multiply",
            "fill_percent": 100.0,
            "grid_rotation_degrees": 0.0,
            "solver_mode": "Area-Preserving",
            "sampling_mode": "Area Average",
            "area_proportional": True,
            "enforce_min_gap": True,
            "gap_resolution_strategy": "Shrink",
            "center_grid": True,
            "lloyd_iterations": 3,
            "random_seed": 42,
            "discrete_diameters": [],
        }

    def solve(
        self,
        gray: Image.Image,
        config: SolverConfig,
        *,
        cancel_event: threading.Event | None = None,
    ) -> SolverResult:
        """Run the upgraded pattern solver directly and store the latest metrics."""
        result = self.solver.solve(gray, config, cancel_event=cancel_event)
        self.last_result = result
        self.last_metrics = result.metrics
        return result

    def generate_holes_data(
        self,
        gray: Image.Image,
        num_cols: int,
        num_rows: int,
        physical_width: float,
        physical_height: float,
        horizontal_spacing: float,
        vertical_spacing: float,
        grid_type: str,
        min_d: float,
        max_d: float,
        mapping_type: str,
        invert_mapping: bool,
        dark_percent: float,
        light_percent: float,
        threshold_grayscale: int,
        border_distance: float,
        include_partial: bool,
        shape_type: str,
        num_sides: int,
        rotation_angle: float,
        num_rings: int,
        angular_steps: int,
        polar_center_x: float,
        polar_center_y: float,
        voronoi_seeds: int,
        voronoi_min_scale: float = 0.3,
        voronoi_max_scale: float = 0.8,
        power_exponent: float = 2.0,
        cellsize: float | None = None,
        selected_custom_shape: dict[str, Any] | None = None,
        min_gap: float = 0.08,
        moire_frequency1: int | None = None,
        moire_frequency2: int | None = None,
        moire_angle1: float | None = None,
        moire_angle2: float | None = None,
        moire_blend_mode: str | None = None,
        grid_rotation_degrees: float = 0.0,
        *,
        fill_percent: float | None = None,
        solver_mode: str = "Area-Preserving",
        sampling_mode: str = "Area Average",
        area_proportional: bool = True,
        enforce_min_gap: bool = True,
        gap_resolution_strategy: str = "Shrink",
        center_grid: bool = True,
        lloyd_iterations: int = 3,
        random_seed: int = 42,
        discrete_diameters: list[float] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        """Generate hole positions and sizes from a processed grayscale image."""
        try:
            effective_fill = (
                float(fill_percent)
                if fill_percent is not None
                else float(getattr(self, "fill_percent_value", 100.0))
            )
            config = SolverConfig(
                physical_width=physical_width,
                physical_height=physical_height,
                horizontal_spacing=horizontal_spacing,
                vertical_spacing=vertical_spacing,
                grid_type=grid_type,
                min_d=min_d,
                max_d=max_d,
                min_gap=min_gap,
                border_distance=border_distance,
                include_partial=include_partial,
                mapping_type=mapping_type,
                invert_mapping=invert_mapping,
                power_exponent=power_exponent,
                dark_percent=dark_percent,
                light_percent=light_percent,
                threshold_grayscale=threshold_grayscale,
                fill_percent=effective_fill,
                shape_type=shape_type,
                num_sides=num_sides,
                rotation_angle=rotation_angle,
                selected_custom_shape=selected_custom_shape,
                grid_rotation_degrees=grid_rotation_degrees,
                num_rings=num_rings,
                angular_steps=angular_steps,
                polar_center_x=polar_center_x,
                polar_center_y=polar_center_y,
                voronoi_seeds=voronoi_seeds,
                voronoi_min_scale=voronoi_min_scale,
                voronoi_max_scale=voronoi_max_scale,
                cellsize=cellsize,
                moire_frequency1=(
                    moire_frequency1
                    if moire_frequency1 is not None
                    else int(self.defaults["moire_frequency1"])
                ),
                moire_frequency2=(
                    moire_frequency2
                    if moire_frequency2 is not None
                    else int(self.defaults["moire_frequency2"])
                ),
                moire_angle1=(
                    moire_angle1
                    if moire_angle1 is not None
                    else float(self.defaults["moire_angle1"])
                ),
                moire_angle2=(
                    moire_angle2
                    if moire_angle2 is not None
                    else float(self.defaults["moire_angle2"])
                ),
                moire_blend_mode=(
                    moire_blend_mode
                    if moire_blend_mode is not None
                    else str(self.defaults["moire_blend_mode"])
                ),
                solver_mode=solver_mode,
                sampling_mode=sampling_mode,
                area_proportional=area_proportional,
                enforce_min_gap=enforce_min_gap,
                gap_resolution_strategy=gap_resolution_strategy,
                center_grid=center_grid,
                lloyd_iterations=lloyd_iterations,
                random_seed=random_seed,
                discrete_diameters=discrete_diameters or [],
            )
            result = self.solve(gray, config, cancel_event=cancel_event)
            return result.holes
        except HolioError:
            raise
        except Exception as exc:
            raise HolioError(f"Error generating holes data: {exc}") from exc

    def _apply_mapping(
        self, norm: np.ndarray, mapping_type: str, power_exponent: float
    ) -> np.ndarray:
        """Apply mapping function to an array (preserved for backwards compatibility)."""
        return PatternSolver.apply_mapping(norm, mapping_type, power_exponent)

    def _apply_single_mapping(
        self, value: float, mapping_type: str, power_exponent: float
    ) -> float:
        """Apply mapping function to a single scalar (preserved for backwards compatibility)."""
        return float(
            PatternSolver.apply_mapping(
                np.array([value], dtype=np.float64), mapping_type, power_exponent
            )[0]
        )
