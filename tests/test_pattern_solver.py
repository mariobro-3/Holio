"""Tests for the upgraded PatternSolver engine and HoleGenerator facade."""
from __future__ import annotations

import threading

import numpy as np
import pytest
from PIL import Image

from core.hole_generator import HoleGenerator
from core.pattern_solver import PatternSolver, SolverConfig
from core.security import ResourceLimitError, ResourceLimits, parse_safe_svg_shape


@pytest.fixture
def ramp_image() -> Image.Image:
    arr = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1))
    return Image.fromarray(arr, mode="L")


@pytest.fixture
def solver() -> PatternSolver:
    return PatternSolver()


class TestSolverAllGridsAndConstraints:
    @pytest.mark.parametrize(
        "grid_type", ["Square", "Hexagonal", "Polar", "Voronoi", "Moiré", "Adaptive Stipple"]
    )
    def test_all_grids_zero_overlaps_and_valid_bounds(self, solver, ramp_image, grid_type):
        cfg = SolverConfig(
            physical_width=16.0,
            physical_height=12.0,
            horizontal_spacing=0.58,
            vertical_spacing=0.58,
            grid_type=grid_type,
            min_d=0.1,
            max_d=0.5,
            min_gap=0.08,
            border_distance=0.25,
            voronoi_seeds=150,
            grid_rotation_degrees=18.0,
            lloyd_iterations=3,
        )
        res = solver.solve(ramp_image, cfg)
        assert res.metrics.hole_count > 0
        assert res.metrics.overlap_count == 0
        assert 0.0 < res.metrics.open_area_percent < 100.0
        assert res.metrics.total_cut_length > 0.0
        if res.metrics.min_achieved_gap is not None:
            assert res.metrics.min_achieved_gap >= cfg.min_gap - 1e-5
        if res.metrics.min_edge_clearance is not None:
            assert res.metrics.min_edge_clearance >= cfg.border_distance - 1e-4

    def test_fill_percent_zero_returns_zero_holes(self, solver, ramp_image):
        # Regression test: previously fill_percent=0 returned 100% of holes
        cfg = SolverConfig(physical_width=12.0, physical_height=12.0, fill_percent=0.0)
        res = solver.solve(ramp_image, cfg)
        assert res.holes == []
        assert res.metrics.hole_count == 0

        res_half = solver.solve(
            ramp_image, SolverConfig(physical_width=12.0, physical_height=12.0, fill_percent=40.0)
        )
        res_full = solver.solve(
            ramp_image, SolverConfig(physical_width=12.0, physical_height=12.0, fill_percent=100.0)
        )
        assert 0 < res_half.metrics.hole_count < res_full.metrics.hole_count

    def test_dark_and_light_percentile_clipping_actually_applied(self, solver):
        # Mid-range image (values 80..175): clipping 10% stretches contrast -> larger max & smaller min holes
        arr = np.tile(np.linspace(80, 175, 128, dtype=np.uint8), (128, 1))
        img = Image.fromarray(arr, mode="L")
        res_unclipped = solver.solve(
            img, SolverConfig(physical_width=12.0, physical_height=12.0, dark_percent=0.0, light_percent=0.0)
        )
        res_clipped = solver.solve(
            img, SolverConfig(physical_width=12.0, physical_height=12.0, dark_percent=10.0, light_percent=10.0)
        )
        span_unclipped = max(h["radius"] for h in res_unclipped.holes) - min(h["radius"] for h in res_unclipped.holes)
        span_clipped = max(h["radius"] for h in res_clipped.holes) - min(h["radius"] for h in res_clipped.holes)
        assert span_clipped > span_unclipped * 1.5

    @pytest.mark.parametrize("grid_type", ["Square", "Hexagonal", "Moiré"])
    def test_rotated_grid_covers_all_four_quadrants(self, solver, ramp_image, grid_type):
        # Regression test: previously Moiré dropped half the panel when rotated
        cfg = SolverConfig(
            physical_width=20.0,
            physical_height=20.0,
            grid_type=grid_type,
            grid_rotation_degrees=37.0,
        )
        res = solver.solve(ramp_image, cfg)
        xs = np.array([h["x"] for h in res.holes])
        ys = np.array([h["y"] for h in res.holes])
        assert np.any((xs < 8.0) & (ys < 8.0))
        assert np.any((xs > 12.0) & (ys < 8.0))
        assert np.any((xs < 8.0) & (ys > 12.0))
        assert np.any((xs > 12.0) & (ys > 12.0))

    def test_square_grid_centered_symmetrically(self, solver, ramp_image):
        cfg = SolverConfig(
            physical_width=20.0,
            physical_height=20.0,
            horizontal_spacing=0.6,
            vertical_spacing=0.6,
            grid_type="Square",
            center_grid=True,
            grid_rotation_degrees=0.0,
        )
        res = solver.solve(ramp_image, cfg)
        xs = np.array([h["x"] for h in res.holes])
        ys = np.array([h["y"] for h in res.holes])
        left_margin = float(xs.min())
        right_margin = 20.0 - float(xs.max())
        top_margin = float(ys.min())
        bottom_margin = 20.0 - float(ys.max())
        assert abs(left_margin - right_margin) < 1e-6
        assert abs(top_margin - bottom_margin) < 1e-6


class TestVoronoiAndPolarUpgrades:
    @pytest.mark.parametrize("seeds", [1, 2, 3, 25, 100])
    def test_voronoi_bounded_handles_small_and_normal_seeds_no_dropped_borders(self, solver, seeds):
        dark = Image.new("L", (64, 64), 40)
        cfg = SolverConfig(
            physical_width=20.0,
            physical_height=20.0,
            grid_type="Voronoi",
            voronoi_seeds=seeds,
            min_d=0.05,
            max_d=10.0,
            min_gap=0.05,
            lloyd_iterations=3,
        )
        res = solver.solve(dark, cfg)
        # Mirrored bounding walls preserve EVERY seed (zero dropped border cells!)
        assert res.metrics.hole_count == seeds
        assert res.metrics.overlap_count == 0

    def test_voronoi_deterministic_without_mutating_global_rng(self, solver, ramp_image):
        np.random.seed(999)
        expected_next = float(np.random.rand())

        np.random.seed(999)
        cfg = SolverConfig(
            physical_width=12.0, physical_height=12.0, grid_type="Voronoi", voronoi_seeds=80, random_seed=77
        )
        r1 = solver.solve(ramp_image, cfg)
        r2 = solver.solve(ramp_image, cfg)
        actual_next = float(np.random.rand())

        assert actual_next == expected_next
        assert [(h["x"], h["y"]) for h in r1.holes] == [(h["x"], h["y"]) for h in r2.holes]

    def test_polar_inner_ring_never_overlaps(self, solver):
        dark = Image.new("L", (64, 64), 0)
        cfg = SolverConfig(
            physical_width=20.0,
            physical_height=20.0,
            grid_type="Polar",
            num_rings=12,
            angular_steps=72,
            min_d=0.1,
            max_d=0.8,
            min_gap=0.15,
        )
        res = solver.solve(dark, cfg)
        assert res.metrics.hole_count > 10
        assert res.metrics.overlap_count == 0
        assert res.metrics.min_achieved_gap is not None
        assert res.metrics.min_achieved_gap >= 0.15 - 1e-6

    def test_uniform_hole_diameter_min_equals_max(self, solver, ramp_image):
        cfg = SolverConfig(
            physical_width=12.0,
            physical_height=12.0,
            min_d=0.25,
            max_d=0.25,
            min_gap=0.1,
            horizontal_spacing=0.35,
            vertical_spacing=0.35,
        )
        res = solver.solve(ramp_image, cfg)
        assert res.metrics.hole_count > 0
        assert res.metrics.overlap_count == 0
        assert all(abs(h["radius"] * 2.0 - 0.25) < 1e-6 for h in res.holes)


class TestTonalAccuracyAndCollisionSolvers:
    def test_area_proportional_beats_linear_diameter_on_ramp(self, solver, ramp_image):
        res_lin = solver.solve(
            ramp_image,
            SolverConfig(
                physical_width=24.0,
                physical_height=24.0,
                solver_mode="Standard",
                area_proportional=False,
            ),
        )
        res_area = solver.solve(
            ramp_image,
            SolverConfig(
                physical_width=24.0,
                physical_height=24.0,
                solver_mode="Area-Preserving",
                area_proportional=True,
            ),
        )
        assert res_area.metrics.tonal_rmse < res_lin.metrics.tonal_rmse

    def test_error_diffused_discrete_dies_quantizes_and_improves_rmse(self, solver, ramp_image):
        dies = [0.15, 0.30, 0.50]
        res_std = solver.solve(
            ramp_image,
            SolverConfig(
                physical_width=24.0,
                physical_height=24.0,
                solver_mode="Area-Preserving",
                discrete_diameters=dies,
            ),
        )
        res_ed = solver.solve(
            ramp_image,
            SolverConfig(
                physical_width=24.0,
                physical_height=24.0,
                solver_mode="Error-Diffused",
                discrete_diameters=dies,
            ),
        )
        # Every hole diameter must match one of the CNC punch dies
        for h in res_ed.holes:
            d = h["radius"] * 2.0
            assert any(abs(d - t) < 1e-6 for t in dies)
        assert res_ed.metrics.tonal_rmse < res_std.metrics.tonal_rmse

    @pytest.mark.parametrize("strategy", ["Shrink", "Relax", "Prune"])
    def test_kdtree_collision_solver_resolves_forced_overlaps(self, solver, strategy):
        dark = Image.new("L", (64, 64), 0)
        # Intentionally tight spacing (0.35" < max_d 0.5" + min_gap 0.08")
        cfg = SolverConfig(
            physical_width=10.0,
            physical_height=10.0,
            horizontal_spacing=0.35,
            vertical_spacing=0.35,
            min_d=0.1,
            max_d=0.5,
            min_gap=0.08,
            enforce_min_gap=True,
            gap_resolution_strategy=strategy,
            solver_mode="Relaxed (Lloyd/Force)" if strategy == "Relax" else "Area-Preserving",
        )
        res = solver.solve(dark, cfg)
        assert res.metrics.hole_count > 0
        assert res.metrics.overlap_count == 0
        assert res.metrics.min_achieved_gap is not None
        assert res.metrics.min_achieved_gap >= 0.08 - 1e-6

    def test_resource_limit_blocks_huge_grid(self, ramp_image):
        strict = PatternSolver(limits=ResourceLimits(max_grid_candidates=500))
        with pytest.raises(ResourceLimitError):
            strict.solve(
                ramp_image,
                SolverConfig(
                    physical_width=100.0,
                    physical_height=100.0,
                    horizontal_spacing=0.5,
                    vertical_spacing=0.5,
                ),
            )

    def test_cooperative_cancellation(self, solver, ramp_image):
        ev = threading.Event()
        ev.set()
        res = solver.solve(ramp_image, SolverConfig(), cancel_event=ev)
        assert res.holes == []
        assert "Cancelled" in res.warnings

    def test_legacy_hole_generator_facade_and_custom_shape(self, ramp_image):
        hg = HoleGenerator()
        star_svg = b'<svg xmlns="http://www.w3.org/2000/svg"><polygon points="0,-10 3,-3 10,0 3,3 0,10 -3,3 -10,0 -3,-3"/></svg>'
        shape = parse_safe_svg_shape(star_svg, name="Star")
        holes = hg.generate_holes_data(
            ramp_image, 10, 10, 10.0, 10.0, 0.6, 0.6,
            "Square", 0.1, 0.5, "Linear", False, 5.0, 5.0,
            0, 0.25, False, "Custom", 6, 15.0, 10, 24, 0.5, 0.5, 100,
            selected_custom_shape=shape,
        )
        assert len(holes) > 0
        assert holes[0]["shape_type"] == "CustomPath"
        assert hg.last_metrics is not None
        assert hg.last_metrics.overlap_count == 0
