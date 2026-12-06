"""Headless PyQt6 UI integration tests verifying bugfixes, threading, units, and project I/O."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtWidgets import QApplication

from core.security import SecurityError
from ui.main_window import HolioMainWindow, _get_app_base_path


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qapp):
    win = HolioMainWindow()
    yield win
    win.close()
    qapp.processEvents()


def _wait_until(qapp, predicate, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for async UI condition")


class TestHeadlessUI:
    def test_base_path_finds_repo_root_readme(self):
        base = _get_app_base_path()
        assert os.path.isfile(os.path.join(base, "README.md"))

    def test_unit_conversion_roundtrip_and_auto_detect_in_mm(self, window):
        # Switch to mm and back -> panel dimensions must NOT corrupt by 25.4x
        window.app_state.set("panel_width", 48.0, silent=True)
        window.app_state.set("panel_height", 24.0, silent=True)
        window._sync_controls_from_state()

        window.units_combo.setCurrentText("mm")
        assert pytest.approx(window.width_spin.value(), rel=1e-4) == 48.0 * 25.4
        assert pytest.approx(window.app_state["panel_width"], rel=1e-4) == 48.0

        # Auto-detect panel size while in mm mode (previously shrank 48" -> 1.89"!)
        window.app_state.current_image = Image.new("RGB", (200, 100), (120, 120, 120))
        window.auto_detect_panel_size()
        assert pytest.approx(window.app_state["panel_height"], rel=1e-4) == 48.0
        assert pytest.approx(window.app_state["panel_width"], rel=1e-4) == 96.0
        assert pytest.approx(window.height_spin.value(), rel=1e-4) == 48.0 * 25.4

        window.units_combo.setCurrentText("Inches")
        assert pytest.approx(window.width_spin.value(), rel=1e-4) == 96.0

    def test_filter_toggles_and_voronoi_clamping_and_visibility(self, window):
        # Filter containers toggle cleanly
        window.unsharp_check.setChecked(True)
        assert not window.unsharp_params_widget.isHidden()
        window.emboss_check.setChecked(True)
        assert not window.emboss_params_widget.isHidden()
        window.noise_check.setChecked(True)
        assert not window.noise_params_widget.isHidden()

        # Voronoi min/max clamping actually clamps (previously broken tautology)
        window.voronoi_max_scale_spin.setValue(0.6)
        window.voronoi_min_scale_spin.setValue(0.9)
        assert window.voronoi_min_scale_spin.value() <= 0.6001
        assert window.app_state["voronoi_min_scale"] <= 0.6001

        # Returning from Voronoi to Square with Circle must NOT reveal sides_container
        window.shape_combo.setCurrentText("Circle")
        window.grid_combo.setCurrentText("Voronoi")
        assert window.sides_container.isHidden()
        window.grid_combo.setCurrentText("Square")
        assert window.sides_container.isHidden()
        window.shape_combo.setCurrentText("Polygon")
        assert not window.sides_container.isHidden()

    def test_background_processing_solving_and_empty_preview_clear(self, qapp, window):
        arr = np.tile(np.linspace(0, 255, 128, dtype=np.uint8), (128, 1))
        window.app_state.current_image = Image.fromarray(arr, mode="L")
        window.app_state.update_many(
            {"panel_width": 12.0, "panel_height": 12.0, "min_d": 0.1, "max_d": 0.5, "min_gap": 0.08},
            silent=True,
        )
        window._sync_controls_from_state()

        window.process_image()
        _wait_until(
            qapp,
            lambda: len(window.app_state.holes_data) > 0 and window.app_state.last_metrics is not None,
        )
        assert window.app_state.last_metrics.overlap_count == 0
        assert "Pattern ready" in window.status_bar.currentMessage()
        assert window.metric_chips["open"].text().endswith("% open")
        assert window.canvas_stack.currentWidget() is window.final_image_scroll

        # Setting blur_radius MUST trigger image reprocessing (previously did nothing!)
        prev_proc_id = window._proc_request_id
        window.blur_spin.setValue(2.0)
        _wait_until(qapp, lambda: window._proc_request_id > prev_proc_id)
        _wait_until(qapp, lambda: len(window._active_workers) == 0)

        # Setting fill_percent to 0 must produce 0 holes AND clear the preview cleanly
        window.fill_slider.setValue(0)
        _wait_until(
            qapp,
            lambda: len(window.app_state.holes_data) == 0 and len(window._active_workers) == 0,
        )
        assert window.original_pixmap is None
        assert window.canvas_stack.currentWidget() is window.empty_state
        assert not window.empty_open_button.isVisibleTo(window.empty_state)
        assert all(chip.isHidden() for chip in window.metric_chips.values())

    def test_project_save_load_roundtrip_and_security_rejection(self, qapp, window, tmp_path: Path):
        img_path = tmp_path / "sample.png"
        Image.new("L", (64, 64), 80).save(img_path)

        proj_path = tmp_path / "test.holio.json"
        payload = {
            "version": "2.0",
            "image_path": str(img_path),
            "state": {
                "units": "mm",
                "panel_width": 20.0,
                "panel_height": 10.0,
                "fill_percent": 75.0,
                "grid_rotation_degrees": 30.0,
                "solver_mode": "Error-Diffused",
                "discrete_diameters": [0.125, 0.25, 0.5],
            },
        }
        proj_path.write_text(json.dumps(payload), encoding="utf-8")

        window._load_project_from_path(str(proj_path))
        _wait_until(qapp, lambda: len(window._active_workers) == 0 and window.app_state.processed_image is not None)
        assert window.app_state["units"] == "mm"
        assert pytest.approx(window.app_state["panel_width"], rel=1e-4) == 20.0
        assert pytest.approx(window.width_spin.value(), rel=1e-4) == 20.0 * 25.4
        assert window.app_state["fill_percent"] == 75.0
        assert window.app_state["grid_rotation_degrees"] == 30.0
        assert window.app_state["solver_mode"] == "Error-Diffused"

        # Malicious project with UNC image_path must raise SecurityError
        evil_proj = tmp_path / "evil.holio.json"
        evil_proj.write_text(
            json.dumps({"version": "1.0", "image_path": r"\\evil.host\share\x.png", "state": {}}),
            encoding="utf-8",
        )
        with pytest.raises(SecurityError):
            window._load_project_from_path(str(evil_proj))

    def test_threshold_slider_updates_state_and_explains_effect(self, window):
        window.threshold_slider.setValue(100)
        assert window.app_state["threshold_grayscale"] == 100
        assert "lighter than 155" in window.threshold_hint.text()

        window.larger_for_combo.setCurrentText("Lighter areas")
        assert "darker than 100" in window.threshold_hint.text()

        window.threshold_slider.setValue(0)
        assert window.threshold_hint.text().startswith("Off")

    def test_wheel_over_unfocused_control_does_not_change_it(self, window):
        def wheel_up() -> QWheelEvent:
            return QWheelEvent(
                QPointF(5, 5),
                QPointF(5, 5),
                QPoint(0, 0),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )

        slider = window.threshold_slider
        assert not slider.hasFocus()
        QApplication.sendEvent(slider, wheel_up())
        assert slider.value() == 0
        assert window.app_state["threshold_grayscale"] == 0

        # Sanity check: without the guard the same wheel event would have moved it.
        slider.removeEventFilter(window._wheel_guard)
        QApplication.sendEvent(slider, wheel_up())
        assert slider.value() > 0

    def test_aspect_lock_keeps_panel_proportions(self, window):
        window.app_state.update_many({"panel_width": 48.0, "panel_height": 24.0}, silent=True)
        window._sync_controls_from_state()
        assert window.aspect_lock_check.isChecked()

        window.width_spin.setValue(96.0)
        assert pytest.approx(window.app_state["panel_height"], rel=1e-4) == 48.0
        assert pytest.approx(window.height_spin.value(), rel=1e-4) == 48.0

        window.aspect_lock_check.setChecked(False)
        window.width_spin.setValue(60.0)
        assert pytest.approx(window.app_state["panel_width"], rel=1e-4) == 60.0
        assert pytest.approx(window.app_state["panel_height"], rel=1e-4) == 48.0

    def test_dark_theme_is_the_default(self):
        from ui.main_window import DEFAULT_APP_STATE

        assert DEFAULT_APP_STATE["theme"] == "Dark"

    def test_solver_mode_controls_explain_fallbacks(self, window):
        window.grid_combo.setCurrentText("Polar")
        window.solver_mode_combo.setCurrentText("Error-Diffused")
        assert "Square or Hexagonal" in window.solver_mode_hint.text()
        assert window.area_prop_check.isChecked() and not window.area_prop_check.isEnabled()

        window.solver_mode_combo.setCurrentText("Standard")
        assert not window.area_prop_check.isChecked() and not window.area_prop_check.isEnabled()
        assert window.app_state["area_proportional"] is True  # stored preference untouched

        window.solver_mode_combo.setCurrentText("Relaxed (Lloyd/Force)")
        assert "evenly spaced" in window.solver_mode_hint.text()
        assert window.area_prop_check.isEnabled()

        window.grid_combo.setCurrentText("Voronoi")
        assert not window.include_partial_check.isEnabled()
        window.grid_combo.setCurrentText("Square")
        assert window.include_partial_check.isEnabled()

    def test_density_controls_default_to_auto(self, window):
        for spin in (window.polar_rings_spin, window.polar_rays_spin, window.voronoi_seeds_spin):
            assert spin.value() == 0
            assert spin.text() == "Auto"

    def test_reset_to_defaults_restores_all_controls(self, window):
        window.app_state.current_image = None
        window.units_combo.setCurrentText("mm")
        window.blur_spin.setValue(4.0)
        window.gamma_spin.setValue(2.5)
        window.fill_slider.setValue(40)
        window.grid_rotation_spin.setValue(45.0)
        window.solver_mode_combo.setCurrentText("Error-Diffused")

        window.reset_to_defaults()
        assert window.app_state["units"] == "Inches"
        assert window.app_state["blur_radius"] == 0.0
        assert window.app_state["gamma"] == 1.0
        assert window.app_state["fill_percent"] == 100.0
        assert window.app_state["grid_rotation_degrees"] == 0.0
        assert window.app_state["solver_mode"] == "Area-Preserving"
        assert pytest.approx(window.width_spin.value(), rel=1e-4) == 48.0

    def test_rapid_control_changes_and_immediate_close_no_thread_crash(self, qapp):
        win = HolioMainWindow()
        arr = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        win.app_state.current_image = Image.fromarray(arr, mode="L")
        win.app_state.processed_image = win.app_state.current_image
        win.app_state.update_many({"panel_width": 12.0, "panel_height": 12.0}, silent=True)

        # Rapidly spawn overlapping processing & generation requests
        for i in range(6):
            win.brightness_slider.setValue(80 + i * 15)
            win.grid_rotation_spin.setValue(i * 10.0)
            win.process_image()
            win.generate_holes()
            qapp.processEvents()

        # Closing immediately must cleanly cancel and join all worker threads without crashing
        win.close()
        qapp.processEvents()
        assert all(not t.isRunning() for t, _ in list(win._active_workers))
