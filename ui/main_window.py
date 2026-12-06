"""
PyQt6 Main Window for Holio.

Includes thread-safe debounced background processing with cooperative cancellation,
unit-consistent state synchronization, hardened project/image/SVG I/O, and full
controls for the upgraded PatternSolver engine.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import sys
import threading
from typing import Any

from PyQt6.QtCore import QObject, QSignalBlocker, QSize, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QAction, QDesktopServices, QIcon, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.exporters import Exporters
from core.hole_generator import HoleGenerator
from core.image_processor import ImageProcessor
from core.pattern_solver import SolverConfig, SolverMetrics
from core.security import (
    DEFAULT_LIMITS,
    HolioError,
    atomic_write_bytes,
    atomic_write_text,
    clamp_finite_float,
    clamp_int,
    get_user_data_dir,
    is_path_within_directory,
    parse_safe_svg_shape,
    read_log_tail,
    safe_load_json,
    safe_open_image,
    sanitize_log_text,
    validate_discrete_diameters,
    validate_project_payload,
    validate_state_dict,
)


def _get_app_base_path() -> str:
    """Return repository/bundle root path (PyInstaller-aware)."""
    try:
        if hasattr(sys, "_MEIPASS"):
            return str(sys._MEIPASS)
        # ui/main_window.py -> parent is repo root
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    except Exception:
        return os.path.abspath(".")


DEFAULT_APP_STATE: dict[str, Any] = {
    # Panel settings (always stored internally in Inches)
    "panel_width": 48.0,
    "panel_height": 48.0,
    # Image adjustments
    "brightness": 1.0,
    "contrast": 1.0,
    "sharpness": 1.0,
    "saturation": 1.0,
    "gamma": 1.0,
    "blur_radius": 0.0,
    # Filters
    "apply_equalize": False,
    "apply_unsharp": False,
    "unsharp_radius": 2.0,
    "unsharp_percent": 150,
    "unsharp_threshold": 3,
    "apply_edge_detection": False,
    "edge_detection_type": "Sobel",
    "edge_detection_strength": 0.5,
    "apply_emboss": False,
    "emboss_strength": 0.5,
    "emboss_direction": "North",
    "apply_noise_reduction": False,
    "noise_reduction_type": "Median",
    "noise_reduction_strength": 0.5,
    # Hole settings
    "border_distance": 0.25,
    "min_gap": 0.08,
    "min_d": 0.1,
    "max_d": 0.5,
    "dark_percent": 5.0,
    "light_percent": 5.0,
    "threshold_grayscale": 0,
    "larger_for": "Darker areas",
    "include_partial": False,
    "grid_type": "Square",
    "mode": "Auto (best fit)",
    "mapping_type": "Linear",
    "shape_type": "Circle",
    "num_sides": 6,
    "rotation_angle": 0.0,
    "grid_rotation_degrees": 0.0,
    "power_exponent": 2.0,
    "fill_percent": 100.0,
    # Grid specific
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
    # Pattern solver engine settings
    "solver_mode": "Area-Preserving",
    "sampling_mode": "Area Average",
    "area_proportional": True,
    "enforce_min_gap": True,
    "gap_resolution_strategy": "Shrink",
    "center_grid": True,
    "lloyd_iterations": 3,
    "random_seed": 42,
    "discrete_diameters": [],
    # Custom shapes
    "custom_svg_shapes": [],
    "selected_custom_shape": None,
    # UI settings
    "aspect_ratio_locked": True,
    "units": "Inches",
    "theme": "Light",
    "analytics_enabled": False,
}

_IMAGE_PROCESSING_KEYS = frozenset(
    {
        "brightness",
        "contrast",
        "sharpness",
        "saturation",
        "gamma",
        "blur_radius",
        "apply_equalize",
        "apply_unsharp",
        "unsharp_radius",
        "unsharp_percent",
        "unsharp_threshold",
        "apply_edge_detection",
        "edge_detection_type",
        "edge_detection_strength",
        "apply_emboss",
        "emboss_strength",
        "emboss_direction",
        "apply_noise_reduction",
        "noise_reduction_type",
        "noise_reduction_strength",
    }
)

_DISPLAY_ONLY_KEYS = frozenset(
    {"units", "theme", "analytics_enabled", "aspect_ratio_locked", "mode", "custom_svg_shapes"}
)


class AppState(QObject):
    """Centralized, validated application state management."""

    state_changed = pyqtSignal()
    key_changed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._data: dict[str, Any] = copy.deepcopy(DEFAULT_APP_STATE)

        # Current image and solve state
        self.current_image = None
        self.processed_image = None
        self.holes_data: list[dict[str, Any]] = []
        self.last_metrics: SolverMetrics | None = None

        # Safely load optional defaults.json overrides from application root
        defaults_path = os.path.join(_get_app_base_path(), "defaults.json")
        if os.path.isfile(defaults_path):
            try:
                overrides = safe_load_json(defaults_path)
                if isinstance(overrides, dict):
                    validated = validate_state_dict(overrides, DEFAULT_APP_STATE)
                    self._data.update(validated)
            except Exception as exc:
                logging.warning("Ignoring invalid defaults.json: %s", sanitize_log_text(exc))

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any, *, silent: bool = False) -> None:
        if self._data.get(key) != value:
            self._data[key] = value
            if not silent:
                self.key_changed.emit(key)
                self.state_changed.emit()

    def update_many(self, values: dict[str, Any], *, silent: bool = True) -> None:
        changed = False
        for k, v in values.items():
            if k in self._data and self._data[k] != v:
                self._data[k] = v
                changed = True
        if changed and not silent:
            self.state_changed.emit()

    def reset(self) -> None:
        self._data = copy.deepcopy(DEFAULT_APP_STATE)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)


class HolioMainWindow(QMainWindow):
    """Main application window for Holio."""

    def __init__(self):
        super().__init__()
        self.app_state = AppState()
        self.image_processor = ImageProcessor()
        self.hole_generator = HoleGenerator()
        self.exporters = Exporters()

        # Background worker lifecycle & cooperative cancellation tracking
        self._active_workers: set[tuple[QThread, QObject]] = set()
        self._proc_request_id: int = 0
        self._gen_request_id: int = 0
        self._gen_cancel_event: threading.Event | None = None
        self._last_image_path: str | None = None
        self._fullscreen_window = None

        # Debounce timers to keep UI smooth during slider drags / spinbox edits
        self._process_timer = QTimer(self)
        self._process_timer.setSingleShot(True)
        self._process_timer.setInterval(100)
        self._process_timer.timeout.connect(self.process_image)

        self._generate_timer = QTimer(self)
        self._generate_timer.setSingleShot(True)
        self._generate_timer.setInterval(80)
        self._generate_timer.timeout.connect(self.generate_holes)

        self.app_state.key_changed.connect(self._on_state_key_changed)

        self.init_ui()
        self.create_menu_bar()
        self.create_status_bar()
        self._sync_controls_from_state()

    def init_ui(self) -> None:
        """Initialize the user interface."""
        self.setWindowTitle("Holio - Image to Hole Mapping")
        self.setGeometry(100, 100, 1400, 900)

        icon_path = os.path.join(_get_app_base_path(), "icon.ico")
        if os.path.isfile(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        self.main_splitter = QSplitter(Qt.Orientation.Vertical)
        main_layout.addWidget(self.main_splitter)

        self.create_top_images_section()
        self.main_splitter.addWidget(self.top_images_widget)

        self.create_final_image_section()
        self.main_splitter.addWidget(self.final_image_scroll)

        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)

        self.create_control_panel()
        self.apply_theme(self.app_state.get("theme", "Light"))

    def create_top_images_section(self) -> None:
        """Create the collapsible top preview section."""
        self.top_images_widget = QWidget()
        main_layout = QVBoxLayout(self.top_images_widget)

        header_layout = QHBoxLayout()
        header_layout.addWidget(QLabel("Preview Images"))

        self.collapse_button = QToolButton()
        self.collapse_button.setText("▲ Collapse")
        self.collapse_button.setCheckable(True)
        self.collapse_button.setChecked(False)
        self.collapse_button.clicked.connect(self.toggle_preview_collapse)
        header_layout.addStretch()
        header_layout.addWidget(self.collapse_button)
        main_layout.addLayout(header_layout)

        self.images_container = QWidget()
        top_layout = QHBoxLayout(self.images_container)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.addWidget(QLabel("Original Image"))
        self.original_image_label = QLabel("")
        self.original_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.original_image_label.setMinimumSize(200, 150)
        left_layout.addWidget(self.original_image_label)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.addWidget(QLabel("Processed Image"))
        self.processed_image_label = QLabel("")
        self.processed_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.processed_image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.processed_image_label.setMinimumSize(200, 150)
        right_layout.addWidget(self.processed_image_label)

        top_layout.addWidget(left_widget)
        top_layout.addWidget(right_widget)
        main_layout.addWidget(self.images_container)

    def create_final_image_section(self) -> None:
        """Create the bottom scrollable perforation pattern preview."""
        self.final_image_scroll = QScrollArea()
        self.final_image_scroll.setWidgetResizable(True)
        self.final_image_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.final_image_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.final_image_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)

        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)

        header_layout = QHBoxLayout()
        header_layout.addWidget(QLabel("Final Holio Image (Perforation Pattern)"))

        zoom_layout = QHBoxLayout()
        self.zoom_out_button = QPushButton("-")
        self.zoom_out_button.setMaximumWidth(30)
        self.zoom_out_button.clicked.connect(self.zoom_out)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setMinimumWidth(50)

        self.zoom_in_button = QPushButton("+")
        self.zoom_in_button.setMaximumWidth(30)
        self.zoom_in_button.clicked.connect(self.zoom_in)

        self.fit_button = QPushButton("Fit")
        self.fit_button.clicked.connect(self.fit_to_window)

        self.fullscreen_button = QPushButton("Full Screen")
        self.fullscreen_button.clicked.connect(self.open_fullscreen_view)

        zoom_layout.addWidget(self.zoom_out_button)
        zoom_layout.addWidget(self.zoom_label)
        zoom_layout.addWidget(self.zoom_in_button)
        zoom_layout.addWidget(self.fit_button)
        zoom_layout.addWidget(self.fullscreen_button)
        zoom_layout.addStretch()

        header_layout.addLayout(zoom_layout)
        scroll_layout.addLayout(header_layout)

        self.final_image_label = QLabel("")
        self.final_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.final_image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.final_image_label.setMinimumSize(400, 300)
        self.final_image_label.setMouseTracking(True)
        self.final_image_label.wheelEvent = self.final_image_wheel_event
        scroll_layout.addWidget(self.final_image_label)

        self.final_image_scroll.setWidget(scroll_widget)

        self.zoom_level = 1.0
        self.original_pixmap: QPixmap | None = None

    def open_fullscreen_view(self) -> None:
        """Open the perforated image in a fullscreen popup window."""
        if not self.original_pixmap:
            return

        class FullscreenImageWindow(QWidget):
            def __init__(self, pixmap: QPixmap, parent=None):
                super().__init__(parent)
                self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
                self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
                self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
                self.setCursor(Qt.CursorShape.ArrowCursor)

                layout = QVBoxLayout(self)
                layout.setContentsMargins(0, 0, 0, 0)

                self.label = QLabel()
                self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.label.setStyleSheet("background: #000;")
                layout.addWidget(self.label)

                self._original = pixmap
                self._fit_to_screen()

            def _fit_to_screen(self):
                if not self._original or self._original.isNull():
                    return
                available = self.size()
                if available.width() <= 0 or available.height() <= 0:
                    available = self.screen().size() if self.screen() else QSize(1920, 1080)
                scaled = self._original.scaled(
                    available,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.label.setPixmap(scaled)

            def keyPressEvent(self, event):
                if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
                    self.close()
                else:
                    super().keyPressEvent(event)

            def mouseDoubleClickEvent(self, event):
                self.close()
                super().mouseDoubleClickEvent(event)

            def resizeEvent(self, event):
                self._fit_to_screen()
                super().resizeEvent(event)

        self._fullscreen_window = FullscreenImageWindow(self.original_pixmap)
        self._fullscreen_window.showFullScreen()

    def zoom_in(self) -> None:
        """Zoom in on the final image."""
        if self.original_pixmap:
            self.zoom_level = min(10.0, self.zoom_level * 1.2)
            self.final_image_scroll.ensureWidgetVisible(self.final_image_label)
            self.update_zoom_display()

    def zoom_out(self) -> None:
        """Zoom out on the final image."""
        if self.original_pixmap:
            self.zoom_level = max(0.1, self.zoom_level / 1.2)
            self.final_image_scroll.ensureWidgetVisible(self.final_image_label)
            self.update_zoom_display()

    def fit_to_window(self) -> None:
        """Fit the final preview image to the available scroll viewport."""
        if not self.original_pixmap or self.original_pixmap.isNull() or not self.final_image_scroll:
            return
        viewport = self.final_image_scroll.viewport()
        available_size = viewport.size() if viewport else self.final_image_scroll.size()
        image_size = self.original_pixmap.size()
        if image_size.width() <= 0 or image_size.height() <= 0:
            return

        avail_w = max(50, available_size.width() - 24)
        avail_h = max(50, available_size.height() - 48)
        scale_x = avail_w / image_size.width()
        scale_y = avail_h / image_size.height()
        self.zoom_level = max(0.05, min(scale_x, scale_y))
        self.update_zoom_display()

    def update_zoom_display(self) -> None:
        """Update the zoom label and scale the final preview pixmap."""
        if not self.original_pixmap or self.original_pixmap.isNull():
            return
        self.zoom_label.setText(f"{self.zoom_level:.0%}")
        original_size = self.original_pixmap.size()
        zoomed_width = max(1, int(round(original_size.width() * self.zoom_level)))
        zoomed_height = max(1, int(round(original_size.height() * self.zoom_level)))
        scaled_pixmap = self.original_pixmap.scaled(
            QSize(zoomed_width, zoomed_height),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.final_image_label.setPixmap(scaled_pixmap)

    def final_image_wheel_event(self, event) -> None:
        """Handle mouse wheel events for zooming."""
        if event.angleDelta().y() > 0:
            self.zoom_in()
        else:
            self.zoom_out()

    def validate_hole_constraints(self, *, interactive: bool = False) -> bool:
        """Validate physical hole and panel constraints without modal popup storms."""
        min_gap = float(self.app_state["min_gap"])
        max_d = float(self.app_state["max_d"])
        min_d = float(self.app_state["min_d"])
        panel_width = float(self.app_state["panel_width"])
        panel_height = float(self.app_state["panel_height"])
        border = float(self.app_state["border_distance"])
        include_partial = bool(self.app_state.get("include_partial", False))

        msg = None
        if min_d <= 0:
            msg = "Minimum hole diameter must be greater than 0."
        elif max_d < min_d:
            msg = "Maximum hole diameter must be >= minimum hole diameter."
        elif not include_partial:
            usable_w = panel_width - 2.0 * border
            usable_h = panel_height - 2.0 * border
            if usable_w < min_d or usable_h < min_d:
                msg = (
                    f"Panel usable area ({usable_w:.2f}\" x {usable_h:.2f}\") after borders "
                    f"is smaller than minimum hole diameter ({min_d:.3f}\")."
                )

        if msg:
            if hasattr(self, "status_bar") and self.status_bar:
                self.status_bar.showMessage(f"Constraint warning: {msg}")
            if interactive:
                QMessageBox.warning(self, "Hole Constraint Warning", msg)
            return False
        return True

    def validate_and_clamp_state(self) -> None:
        """Centralized safe clamping of state values without emitting cascading signals."""
        validated = validate_state_dict(self.app_state._data, DEFAULT_APP_STATE)
        self.app_state.update_many(validated, silent=True)
        self.hole_generator.fill_percent_value = float(self.app_state.get("fill_percent", 100.0))

    def toggle_preview_collapse(self) -> None:
        """Toggle the preview images section visibility."""
        collapsed = self.collapse_button.isChecked()
        self.images_container.setVisible(not collapsed)

        if collapsed:
            self.collapse_button.setText("▼ Expand")
            self.saved_sizes = self.main_splitter.sizes()
            self.main_splitter.setSizes([0, sum(self.saved_sizes)])
        else:
            self.collapse_button.setText("▲ Collapse")
            if hasattr(self, "saved_sizes") and self.saved_sizes:
                self.main_splitter.setSizes(self.saved_sizes)

    # -----------------------------------------------------------------------
    # Control Panel Construction
    # -----------------------------------------------------------------------

    def create_control_panel(self) -> None:
        """Create the dockable control panel."""
        self.control_dock = QDockWidget("Controls", self)
        self.control_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )

        control_container = QWidget()
        control_layout = QVBoxLayout(control_container)

        # ---- Panel Size ----
        panel_group = QGroupBox("Panel Size")
        panel_layout = QVBoxLayout(panel_group)

        units_layout = QHBoxLayout()
        units_layout.addWidget(QLabel("Units:"))
        units_layout.addStretch()
        self.units_combo = QComboBox()
        self.units_combo.addItems(["Inches", "mm"])
        self.units_combo.setFixedWidth(100)
        self.units_combo.currentTextChanged.connect(self.on_units_changed)
        units_layout.addWidget(self.units_combo)
        panel_layout.addLayout(units_layout)

        width_layout = QHBoxLayout()
        width_layout.addWidget(QLabel("Width:"))
        width_layout.addStretch()
        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(0.01, 10000.0 * 25.4)
        self.width_spin.setSingleStep(0.5)
        self.width_spin.setDecimals(4)
        self.width_spin.setFixedWidth(100)
        self.width_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.width_spin.setSuffix('"')
        self.width_spin.setToolTip("Panel width. Units follow selection (Inches/mm).")
        self.width_spin.valueChanged.connect(lambda v: self._set_distance("panel_width", v))
        width_layout.addWidget(self.width_spin)
        panel_layout.addLayout(width_layout)

        height_layout = QHBoxLayout()
        height_layout.addWidget(QLabel("Height:"))
        height_layout.addStretch()
        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(0.01, 10000.0 * 25.4)
        self.height_spin.setSingleStep(0.5)
        self.height_spin.setDecimals(4)
        self.height_spin.setFixedWidth(100)
        self.height_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.height_spin.setSuffix('"')
        self.height_spin.setToolTip("Panel height. Units follow selection (Inches/mm).")
        self.height_spin.valueChanged.connect(lambda v: self._set_distance("panel_height", v))
        height_layout.addWidget(self.height_spin)
        panel_layout.addLayout(height_layout)

        border_layout = QHBoxLayout()
        border_layout.addWidget(QLabel("Border Min:"))
        border_layout.addStretch()
        self.border_spin = QDoubleSpinBox()
        self.border_spin.setRange(0.0, 500.0 * 25.4)
        self.border_spin.setSingleStep(0.05)
        self.border_spin.setDecimals(4)
        self.border_spin.setFixedWidth(100)
        self.border_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.border_spin.setSuffix('"')
        self.border_spin.setToolTip("Minimum solid border clearance around panel edges.")
        self.border_spin.valueChanged.connect(lambda v: self._set_distance("border_distance", v))
        border_layout.addWidget(self.border_spin)
        panel_layout.addLayout(border_layout)

        aspect_row = QHBoxLayout()
        aspect_row.addStretch()
        self.aspect_lock_button = QPushButton("Lock Aspect")
        self.aspect_lock_button.setCheckable(True)
        self.aspect_lock_button.clicked.connect(self.toggle_aspect_lock)
        aspect_row.addWidget(self.aspect_lock_button)
        panel_layout.addLayout(aspect_row)

        control_layout.addWidget(panel_group)

        # ---- Image Adjustments ----
        adjustments_group = QGroupBox("Image Adjustments")
        adjustments_layout = QVBoxLayout(adjustments_group)

        bright_layout = QHBoxLayout()
        bright_layout.addWidget(QLabel("Brightness:"))
        bright_layout.addStretch()
        self.brightness_slider = QSlider(Qt.Orientation.Horizontal)
        self.brightness_slider.setRange(10, 300)
        self.brightness_slider.setFixedWidth(150)
        self.brightness_slider.valueChanged.connect(self.update_brightness)
        bright_layout.addWidget(self.brightness_slider)
        adjustments_layout.addLayout(bright_layout)

        contrast_layout = QHBoxLayout()
        contrast_layout.addWidget(QLabel("Contrast:"))
        contrast_layout.addStretch()
        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(10, 300)
        self.contrast_slider.setFixedWidth(150)
        self.contrast_slider.valueChanged.connect(self.update_contrast)
        contrast_layout.addWidget(self.contrast_slider)
        adjustments_layout.addLayout(contrast_layout)

        sharpness_layout = QHBoxLayout()
        sharpness_layout.addWidget(QLabel("Sharpness:"))
        sharpness_layout.addStretch()
        self.sharpness_slider = QSlider(Qt.Orientation.Horizontal)
        self.sharpness_slider.setRange(10, 300)
        self.sharpness_slider.setFixedWidth(150)
        self.sharpness_slider.valueChanged.connect(self.update_sharpness)
        sharpness_layout.addWidget(self.sharpness_slider)
        adjustments_layout.addLayout(sharpness_layout)

        saturation_layout = QHBoxLayout()
        saturation_layout.addWidget(QLabel("Saturation:"))
        saturation_layout.addStretch()
        self.saturation_slider = QSlider(Qt.Orientation.Horizontal)
        self.saturation_slider.setRange(0, 300)
        self.saturation_slider.setFixedWidth(150)
        self.saturation_slider.valueChanged.connect(self.update_saturation)
        saturation_layout.addWidget(self.saturation_slider)
        adjustments_layout.addLayout(saturation_layout)

        blur_layout = QHBoxLayout()
        blur_layout.addWidget(QLabel("Blur Radius:"))
        blur_layout.addStretch()
        self.blur_spin = QDoubleSpinBox()
        self.blur_spin.setRange(0.0, 20.0)
        self.blur_spin.setDecimals(2)
        self.blur_spin.setSingleStep(0.1)
        self.blur_spin.setFixedWidth(100)
        self.blur_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.blur_spin.valueChanged.connect(lambda v: self.app_state.set("blur_radius", v))
        blur_layout.addWidget(self.blur_spin)
        adjustments_layout.addLayout(blur_layout)

        gamma_layout = QHBoxLayout()
        gamma_layout.addWidget(QLabel("Gamma:"))
        gamma_layout.addStretch()
        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setRange(0.10, 4.0)
        self.gamma_spin.setDecimals(2)
        self.gamma_spin.setSingleStep(0.05)
        self.gamma_spin.setFixedWidth(100)
        self.gamma_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.gamma_spin.valueChanged.connect(lambda v: self.app_state.set("gamma", v))
        gamma_layout.addWidget(self.gamma_spin)
        adjustments_layout.addLayout(gamma_layout)

        control_layout.addWidget(adjustments_group)

        # ---- Filters ----
        filters_group = QGroupBox("Filters")
        filters_layout = QVBoxLayout(filters_group)

        self.equalize_check = QCheckBox("Histogram Equalization")
        self.equalize_check.stateChanged.connect(
            lambda: self.app_state.set("apply_equalize", self.equalize_check.isChecked())
        )
        filters_layout.addWidget(self.equalize_check)

        # Edge Detection
        self.edge_detection_check = QCheckBox("Edge Detection")
        self.edge_detection_check.stateChanged.connect(self.toggle_edge_detection)
        filters_layout.addWidget(self.edge_detection_check)

        self.edge_params_widget = QWidget()
        edge_params_layout = QVBoxLayout(self.edge_params_widget)
        edge_params_layout.setContentsMargins(12, 0, 0, 0)
        self.edge_type_combo = QComboBox()
        self.edge_type_combo.addItems(["Sobel", "Laplacian", "Canny"])
        self.edge_type_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("edge_detection_type", t)
        )
        edge_params_layout.addWidget(self.edge_type_combo)

        self.edge_strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.edge_strength_slider.setRange(0, 100)
        self.edge_strength_slider.valueChanged.connect(
            lambda v: self.app_state.set("edge_detection_strength", v / 100.0)
        )
        edge_params_layout.addWidget(self.edge_strength_slider)
        self.edge_params_widget.setVisible(False)
        filters_layout.addWidget(self.edge_params_widget)

        # Unsharp Mask (container ensures labels + spinboxes toggle together)
        self.unsharp_check = QCheckBox("Unsharp Mask")
        self.unsharp_check.stateChanged.connect(self.toggle_unsharp)
        filters_layout.addWidget(self.unsharp_check)

        self.unsharp_params_widget = QWidget()
        unsharp_params_layout = QHBoxLayout(self.unsharp_params_widget)
        unsharp_params_layout.setContentsMargins(12, 0, 0, 0)
        self.unsharp_radius_spin = QDoubleSpinBox()
        self.unsharp_radius_spin.setRange(0.1, 10.0)
        self.unsharp_radius_spin.setDecimals(2)
        self.unsharp_radius_spin.setSingleStep(0.1)
        self.unsharp_radius_spin.setFixedWidth(70)
        self.unsharp_radius_spin.valueChanged.connect(
            lambda v: self.app_state.set("unsharp_radius", v)
        )
        unsharp_params_layout.addWidget(QLabel("Radius"))
        unsharp_params_layout.addWidget(self.unsharp_radius_spin)

        self.unsharp_percent_spin = QSpinBox()
        self.unsharp_percent_spin.setRange(0, 500)
        self.unsharp_percent_spin.setFixedWidth(65)
        self.unsharp_percent_spin.valueChanged.connect(
            lambda v: self.app_state.set("unsharp_percent", v)
        )
        unsharp_params_layout.addWidget(QLabel("%"))
        unsharp_params_layout.addWidget(self.unsharp_percent_spin)

        self.unsharp_threshold_spin = QSpinBox()
        self.unsharp_threshold_spin.setRange(0, 255)
        self.unsharp_threshold_spin.setFixedWidth(60)
        self.unsharp_threshold_spin.valueChanged.connect(
            lambda v: self.app_state.set("unsharp_threshold", v)
        )
        unsharp_params_layout.addWidget(QLabel("Thr"))
        unsharp_params_layout.addWidget(self.unsharp_threshold_spin)
        self.unsharp_params_widget.setVisible(False)
        filters_layout.addWidget(self.unsharp_params_widget)

        # Emboss
        self.emboss_check = QCheckBox("Emboss")
        self.emboss_check.stateChanged.connect(self.toggle_emboss)
        filters_layout.addWidget(self.emboss_check)

        self.emboss_params_widget = QWidget()
        emboss_row = QHBoxLayout(self.emboss_params_widget)
        emboss_row.setContentsMargins(12, 0, 0, 0)
        self.emboss_strength_spin = QDoubleSpinBox()
        self.emboss_strength_spin.setRange(0.0, 1.0)
        self.emboss_strength_spin.setDecimals(2)
        self.emboss_strength_spin.setSingleStep(0.05)
        self.emboss_strength_spin.setFixedWidth(75)
        self.emboss_strength_spin.valueChanged.connect(
            lambda v: self.app_state.set("emboss_strength", v)
        )
        emboss_row.addWidget(QLabel("Str"))
        emboss_row.addWidget(self.emboss_strength_spin)

        self.emboss_dir_combo = QComboBox()
        self.emboss_dir_combo.addItems(
            ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]
        )
        self.emboss_dir_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("emboss_direction", t)
        )
        emboss_row.addWidget(QLabel("Dir"))
        emboss_row.addWidget(self.emboss_dir_combo)
        self.emboss_params_widget.setVisible(False)
        filters_layout.addWidget(self.emboss_params_widget)

        # Noise Reduction
        self.noise_check = QCheckBox("Noise Reduction")
        self.noise_check.stateChanged.connect(self.toggle_noise_reduction)
        filters_layout.addWidget(self.noise_check)

        self.noise_params_widget = QWidget()
        noise_row = QHBoxLayout(self.noise_params_widget)
        noise_row.setContentsMargins(12, 0, 0, 0)
        self.noise_type_combo = QComboBox()
        self.noise_type_combo.addItems(["Median", "Bilateral"])
        self.noise_type_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("noise_reduction_type", t)
        )
        noise_row.addWidget(QLabel("Type"))
        noise_row.addWidget(self.noise_type_combo)

        self.noise_strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.noise_strength_slider.setRange(0, 100)
        self.noise_strength_slider.setFixedWidth(100)
        self.noise_strength_slider.valueChanged.connect(
            lambda v: self.app_state.set("noise_reduction_strength", v / 100.0)
        )
        noise_row.addWidget(QLabel("Str"))
        noise_row.addWidget(self.noise_strength_slider)
        self.noise_params_widget.setVisible(False)
        filters_layout.addWidget(self.noise_params_widget)

        control_layout.addWidget(filters_group)

        # ---- Hole Settings ----
        hole_group = QGroupBox("Hole Settings")
        hole_layout = QVBoxLayout(hole_group)

        grid_layout = QHBoxLayout()
        grid_layout.addWidget(QLabel("Grid Type:"))
        grid_layout.addStretch()
        self.grid_combo = QComboBox()
        self.grid_combo.addItems(
            ["Square", "Hexagonal", "Polar", "Voronoi", "Moiré", "Adaptive Stipple"]
        )
        self.grid_combo.setFixedWidth(130)
        self.grid_combo.currentTextChanged.connect(self.on_grid_type_changed)
        grid_layout.addWidget(self.grid_combo)
        hole_layout.addLayout(grid_layout)

        min_d_layout = QHBoxLayout()
        min_d_layout.addWidget(QLabel("Min Diameter:"))
        min_d_layout.addStretch()
        self.min_d_spin = QDoubleSpinBox()
        self.min_d_spin.setRange(0.001, 100.0 * 25.4)
        self.min_d_spin.setSingleStep(0.01)
        self.min_d_spin.setDecimals(4)
        self.min_d_spin.setFixedWidth(100)
        self.min_d_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.min_d_spin.setSuffix('"')
        self.min_d_spin.setToolTip("Minimum hole diameter. Smaller values produce finer details.")
        self.min_d_spin.valueChanged.connect(lambda v: self._set_distance("min_d", v))
        min_d_layout.addWidget(self.min_d_spin)
        hole_layout.addLayout(min_d_layout)

        max_d_layout = QHBoxLayout()
        max_d_layout.addWidget(QLabel("Max Diameter:"))
        max_d_layout.addStretch()
        self.max_d_spin = QDoubleSpinBox()
        self.max_d_spin.setRange(0.001, 100.0 * 25.4)
        self.max_d_spin.setSingleStep(0.01)
        self.max_d_spin.setDecimals(4)
        self.max_d_spin.setFixedWidth(100)
        self.max_d_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.max_d_spin.setSuffix('"')
        self.max_d_spin.setToolTip("Maximum hole diameter. Larger values increase open area.")
        self.max_d_spin.valueChanged.connect(lambda v: self._set_distance("max_d", v))
        max_d_layout.addWidget(self.max_d_spin)
        hole_layout.addLayout(max_d_layout)

        min_gap_layout = QHBoxLayout()
        min_gap_layout.addWidget(QLabel("Min Gap:"))
        min_gap_layout.addStretch()
        self.min_gap_spin = QDoubleSpinBox()
        self.min_gap_spin.setRange(0.0, 100.0 * 25.4)
        self.min_gap_spin.setSingleStep(0.01)
        self.min_gap_spin.setDecimals(4)
        self.min_gap_spin.setFixedWidth(100)
        self.min_gap_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.min_gap_spin.setSuffix('"')
        self.min_gap_spin.setToolTip("Minimum solid web thickness between adjacent holes.")
        self.min_gap_spin.valueChanged.connect(lambda v: self._set_distance("min_gap", v))
        min_gap_layout.addWidget(self.min_gap_spin)
        hole_layout.addLayout(min_gap_layout)

        larger_row = QHBoxLayout()
        larger_row.addWidget(QLabel("Larger Holes:"))
        larger_row.addStretch()
        self.larger_for_combo = QComboBox()
        self.larger_for_combo.addItems(["Darker areas", "Lighter areas"])
        self.larger_for_combo.setFixedWidth(130)
        self.larger_for_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("larger_for", t)
        )
        larger_row.addWidget(self.larger_for_combo)
        hole_layout.addLayout(larger_row)

        mapping_row = QHBoxLayout()
        mapping_row.addWidget(QLabel("Mapping:"))
        mapping_row.addStretch()
        self.mapping_combo = QComboBox()
        self.mapping_combo.addItems(
            ["Linear", "Quadratic", "Cubic", "Square Root", "Exponential", "Logarithmic", "Power Law"]
        )
        self.mapping_combo.setFixedWidth(130)
        self.mapping_combo.setToolTip("Transfer curve mapping image luminance to hole size.")
        self.mapping_combo.currentTextChanged.connect(self._on_mapping_changed)
        mapping_row.addWidget(self.mapping_combo)
        hole_layout.addLayout(mapping_row)

        self.power_row_widget = QWidget()
        power_row = QHBoxLayout(self.power_row_widget)
        power_row.setContentsMargins(0, 0, 0, 0)
        self.power_label = QLabel("Power Exponent:")
        power_row.addWidget(self.power_label)
        power_row.addStretch()
        self.power_spin = QDoubleSpinBox()
        self.power_spin.setRange(0.1, 10.0)
        self.power_spin.setDecimals(3)
        self.power_spin.setSingleStep(0.1)
        self.power_spin.setFixedWidth(100)
        self.power_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.power_spin.valueChanged.connect(lambda v: self.app_state.set("power_exponent", v))
        power_row.addWidget(self.power_spin)
        hole_layout.addWidget(self.power_row_widget)

        # Clipping & Threshold controls
        dark_clip_row = QHBoxLayout()
        dark_clip_row.addWidget(QLabel("Dark Clip %:"))
        dark_clip_row.addStretch()
        self.dark_clip_spin = QDoubleSpinBox()
        self.dark_clip_spin.setRange(0.0, 49.0)
        self.dark_clip_spin.setDecimals(1)
        self.dark_clip_spin.setSingleStep(1.0)
        self.dark_clip_spin.setFixedWidth(100)
        self.dark_clip_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.dark_clip_spin.setSuffix("%")
        self.dark_clip_spin.valueChanged.connect(lambda v: self.app_state.set("dark_percent", v))
        dark_clip_row.addWidget(self.dark_clip_spin)
        hole_layout.addLayout(dark_clip_row)

        light_clip_row = QHBoxLayout()
        light_clip_row.addWidget(QLabel("Light Clip %:"))
        light_clip_row.addStretch()
        self.light_clip_spin = QDoubleSpinBox()
        self.light_clip_spin.setRange(0.0, 49.0)
        self.light_clip_spin.setDecimals(1)
        self.light_clip_spin.setSingleStep(1.0)
        self.light_clip_spin.setFixedWidth(100)
        self.light_clip_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.light_clip_spin.setSuffix("%")
        self.light_clip_spin.valueChanged.connect(lambda v: self.app_state.set("light_percent", v))
        light_clip_row.addWidget(self.light_clip_spin)
        hole_layout.addLayout(light_clip_row)

        thresh_row = QHBoxLayout()
        thresh_row.addWidget(QLabel("Threshold (0-255):"))
        thresh_row.addStretch()
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setRange(0, 255)
        self.threshold_spin.setFixedWidth(100)
        self.threshold_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.threshold_spin.valueChanged.connect(
            lambda v: self.app_state.set("threshold_grayscale", v)
        )
        thresh_row.addWidget(self.threshold_spin)
        hole_layout.addLayout(thresh_row)

        self.include_partial_check = QCheckBox("Include Partial Edge Holes")
        self.include_partial_check.stateChanged.connect(
            lambda: self.app_state.set("include_partial", self.include_partial_check.isChecked())
        )
        hole_layout.addWidget(self.include_partial_check)

        # Shape controls
        shape_layout = QHBoxLayout()
        self.shape_label = QLabel("Shape:")
        shape_layout.addWidget(self.shape_label)
        shape_layout.addStretch()
        self.shape_combo = QComboBox()
        self.shape_combo.addItems(["Circle", "Polygon", "Custom"])
        self.shape_combo.setFixedWidth(100)
        self.shape_combo.currentTextChanged.connect(self._on_shape_changed)
        shape_layout.addWidget(self.shape_combo)
        hole_layout.addLayout(shape_layout)

        self.sides_container = QWidget()
        self.sides_layout = QHBoxLayout(self.sides_container)
        self.sides_layout.setContentsMargins(0, 0, 0, 0)
        self.sides_label = QLabel("Sides:")
        self.sides_layout.addWidget(self.sides_label)
        self.sides_layout.addStretch()
        self.sides_spin = QSpinBox()
        self.sides_spin.setRange(3, DEFAULT_LIMITS.max_polygon_sides)
        self.sides_spin.setFixedWidth(100)
        self.sides_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.sides_spin.valueChanged.connect(lambda v: self.app_state.set("num_sides", v))
        self.sides_layout.addWidget(self.sides_spin)
        hole_layout.addWidget(self.sides_container)

        self.custom_shape_widget = QWidget()
        custom_shape_layout = QHBoxLayout(self.custom_shape_widget)
        custom_shape_layout.setContentsMargins(0, 0, 0, 0)
        self.custom_shape_label = QLabel("Shape: None")
        self.import_svg_shape_btn = QPushButton("Import SVG...")
        self.import_svg_shape_btn.clicked.connect(self.import_custom_svg_shape)
        custom_shape_layout.addWidget(self.custom_shape_label)
        custom_shape_layout.addStretch()
        custom_shape_layout.addWidget(self.import_svg_shape_btn)
        hole_layout.addWidget(self.custom_shape_widget)

        fill_layout = QHBoxLayout()
        fill_layout.addWidget(QLabel("Fill %:"))
        fill_layout.addStretch()
        self.fill_slider = QSlider(Qt.Orientation.Horizontal)
        self.fill_slider.setRange(0, 100)
        self.fill_slider.setFixedWidth(150)
        self.fill_slider.setToolTip("Global fill percentage gating (0% = none, 100% = all).")
        self.fill_slider.valueChanged.connect(self.update_fill_percent)
        fill_layout.addWidget(self.fill_slider)
        hole_layout.addLayout(fill_layout)

        # Polar controls container
        self.polar_widget = QWidget()
        self.polar_layout = QVBoxLayout(self.polar_widget)
        self.polar_layout.setContentsMargins(0, 0, 0, 0)

        polar_rings_row = QHBoxLayout()
        polar_rings_row.addWidget(QLabel("Rings:"))
        polar_rings_row.addStretch()
        self.polar_rings_spin = QSpinBox()
        self.polar_rings_spin.setRange(1, 1000)
        self.polar_rings_spin.setFixedWidth(100)
        self.polar_rings_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.polar_rings_spin.valueChanged.connect(lambda v: self.app_state.set("num_rings", v))
        polar_rings_row.addWidget(self.polar_rings_spin)
        self.polar_layout.addLayout(polar_rings_row)

        polar_rays_row = QHBoxLayout()
        polar_rays_row.addWidget(QLabel("Rays:"))
        polar_rays_row.addStretch()
        self.polar_rays_spin = QSpinBox()
        self.polar_rays_spin.setRange(3, 1000)
        self.polar_rays_spin.setFixedWidth(100)
        self.polar_rays_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.polar_rays_spin.valueChanged.connect(
            lambda v: self.app_state.set("angular_steps", v)
        )
        polar_rays_row.addWidget(self.polar_rays_spin)
        self.polar_layout.addLayout(polar_rays_row)

        polar_cx_row = QHBoxLayout()
        polar_cx_row.addWidget(QLabel("Center X:"))
        polar_cx_row.addStretch()
        self.polar_center_x_spin = QDoubleSpinBox()
        self.polar_center_x_spin.setRange(0.0, 1.0)
        self.polar_center_x_spin.setDecimals(4)
        self.polar_center_x_spin.setSingleStep(0.01)
        self.polar_center_x_spin.setFixedWidth(100)
        self.polar_center_x_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.polar_center_x_spin.valueChanged.connect(
            lambda v: self.app_state.set("polar_center_x", v)
        )
        polar_cx_row.addWidget(self.polar_center_x_spin)
        self.polar_layout.addLayout(polar_cx_row)

        polar_cy_row = QHBoxLayout()
        polar_cy_row.addWidget(QLabel("Center Y:"))
        polar_cy_row.addStretch()
        self.polar_center_y_spin = QDoubleSpinBox()
        self.polar_center_y_spin.setRange(0.0, 1.0)
        self.polar_center_y_spin.setDecimals(4)
        self.polar_center_y_spin.setSingleStep(0.01)
        self.polar_center_y_spin.setFixedWidth(100)
        self.polar_center_y_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.polar_center_y_spin.valueChanged.connect(
            lambda v: self.app_state.set("polar_center_y", v)
        )
        polar_cy_row.addWidget(self.polar_center_y_spin)
        self.polar_layout.addLayout(polar_cy_row)
        hole_layout.addWidget(self.polar_widget)

        # Grid rotation
        grid_rot_row = QHBoxLayout()
        self.grid_rot_label = QLabel("Grid Angle:")
        grid_rot_row.addWidget(self.grid_rot_label)
        grid_rot_row.addStretch()
        self.grid_rotation_spin = QDoubleSpinBox()
        self.grid_rotation_spin.setRange(-180.0, 180.0)
        self.grid_rotation_spin.setDecimals(2)
        self.grid_rotation_spin.setSingleStep(1.0)
        self.grid_rotation_spin.setFixedWidth(100)
        self.grid_rotation_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.grid_rotation_spin.setSuffix("°")
        self.grid_rotation_spin.valueChanged.connect(
            lambda v: self.app_state.set("grid_rotation_degrees", v)
        )
        grid_rot_row.addWidget(self.grid_rotation_spin)
        hole_layout.addLayout(grid_rot_row)

        # Voronoi / Stipple controls
        self.voronoi_widget = QWidget()
        self.voronoi_layout = QVBoxLayout(self.voronoi_widget)
        self.voronoi_layout.setContentsMargins(0, 0, 0, 0)

        voro_seed_row = QHBoxLayout()
        voro_seed_row.addWidget(QLabel("Seed Count:"))
        voro_seed_row.addStretch()
        self.voronoi_seeds_spin = QSpinBox()
        self.voronoi_seeds_spin.setRange(1, DEFAULT_LIMITS.max_voronoi_seeds)
        self.voronoi_seeds_spin.setFixedWidth(100)
        self.voronoi_seeds_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.voronoi_seeds_spin.valueChanged.connect(
            lambda v: self.app_state.set("voronoi_seeds", v)
        )
        voro_seed_row.addWidget(self.voronoi_seeds_spin)
        self.voronoi_layout.addLayout(voro_seed_row)

        self.voronoi_scale_widget = QWidget()
        voro_scale_layout = QVBoxLayout(self.voronoi_scale_widget)
        voro_scale_layout.setContentsMargins(0, 0, 0, 0)

        voro_min_row = QHBoxLayout()
        voro_min_row.addWidget(QLabel("Min Scale:"))
        voro_min_row.addStretch()
        self.voronoi_min_scale_spin = QDoubleSpinBox()
        self.voronoi_min_scale_spin.setRange(0.05, 1.0)
        self.voronoi_min_scale_spin.setDecimals(3)
        self.voronoi_min_scale_spin.setSingleStep(0.01)
        self.voronoi_min_scale_spin.setFixedWidth(100)
        self.voronoi_min_scale_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.voronoi_min_scale_spin.valueChanged.connect(self.on_voronoi_min_scale_changed)
        voro_min_row.addWidget(self.voronoi_min_scale_spin)
        voro_scale_layout.addLayout(voro_min_row)

        voro_max_row = QHBoxLayout()
        voro_max_row.addWidget(QLabel("Max Scale:"))
        voro_max_row.addStretch()
        self.voronoi_max_scale_spin = QDoubleSpinBox()
        self.voronoi_max_scale_spin.setRange(0.05, 1.0)
        self.voronoi_max_scale_spin.setDecimals(3)
        self.voronoi_max_scale_spin.setSingleStep(0.01)
        self.voronoi_max_scale_spin.setFixedWidth(100)
        self.voronoi_max_scale_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.voronoi_max_scale_spin.valueChanged.connect(self.on_voronoi_max_scale_changed)
        voro_max_row.addWidget(self.voronoi_max_scale_spin)
        voro_scale_layout.addLayout(voro_max_row)
        self.voronoi_layout.addWidget(self.voronoi_scale_widget)
        hole_layout.addWidget(self.voronoi_widget)

        # Moiré controls
        self.moire_widget = QWidget()
        self.moire_layout = QVBoxLayout(self.moire_widget)
        self.moire_layout.setContentsMargins(0, 0, 0, 0)

        mf1_row = QHBoxLayout()
        mf1_row.addWidget(QLabel("Frequency 1:"))
        mf1_row.addStretch()
        self.moire_freq1_spin = QSpinBox()
        self.moire_freq1_spin.setRange(1, 1000)
        self.moire_freq1_spin.setFixedWidth(100)
        self.moire_freq1_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.moire_freq1_spin.valueChanged.connect(
            lambda v: self.app_state.set("moire_frequency1", v)
        )
        mf1_row.addWidget(self.moire_freq1_spin)
        self.moire_layout.addLayout(mf1_row)

        mf2_row = QHBoxLayout()
        mf2_row.addWidget(QLabel("Frequency 2:"))
        mf2_row.addStretch()
        self.moire_freq2_spin = QSpinBox()
        self.moire_freq2_spin.setRange(1, 1000)
        self.moire_freq2_spin.setFixedWidth(100)
        self.moire_freq2_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.moire_freq2_spin.valueChanged.connect(
            lambda v: self.app_state.set("moire_frequency2", v)
        )
        mf2_row.addWidget(self.moire_freq2_spin)
        self.moire_layout.addLayout(mf2_row)

        ma1_row = QHBoxLayout()
        ma1_row.addWidget(QLabel("Angle 1 (°):"))
        ma1_row.addStretch()
        self.moire_angle1_spin = QDoubleSpinBox()
        self.moire_angle1_spin.setRange(-180.0, 180.0)
        self.moire_angle1_spin.setDecimals(2)
        self.moire_angle1_spin.setSingleStep(0.5)
        self.moire_angle1_spin.setFixedWidth(100)
        self.moire_angle1_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.moire_angle1_spin.setSuffix("°")
        self.moire_angle1_spin.valueChanged.connect(
            lambda v: self.app_state.set("moire_angle1", v)
        )
        ma1_row.addWidget(self.moire_angle1_spin)
        self.moire_layout.addLayout(ma1_row)

        ma2_row = QHBoxLayout()
        ma2_row.addWidget(QLabel("Angle 2 (°):"))
        ma2_row.addStretch()
        self.moire_angle2_spin = QDoubleSpinBox()
        self.moire_angle2_spin.setRange(-180.0, 180.0)
        self.moire_angle2_spin.setDecimals(2)
        self.moire_angle2_spin.setSingleStep(0.5)
        self.moire_angle2_spin.setFixedWidth(100)
        self.moire_angle2_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.moire_angle2_spin.setSuffix("°")
        self.moire_angle2_spin.valueChanged.connect(
            lambda v: self.app_state.set("moire_angle2", v)
        )
        ma2_row.addWidget(self.moire_angle2_spin)
        self.moire_layout.addLayout(ma2_row)

        mblend_row = QHBoxLayout()
        mblend_row.addWidget(QLabel("Blend:"))
        mblend_row.addStretch()
        self.moire_blend_combo = QComboBox()
        self.moire_blend_combo.addItems(["Multiply", "Add", "Minimum", "Maximum"])
        self.moire_blend_combo.setFixedWidth(120)
        self.moire_blend_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("moire_blend_mode", t)
        )
        mblend_row.addWidget(self.moire_blend_combo)
        self.moire_layout.addLayout(mblend_row)
        hole_layout.addWidget(self.moire_widget)

        # Hole rotation angle
        rotation_layout = QHBoxLayout()
        self.rotation_label = QLabel("Shape Rotation:")
        rotation_layout.addWidget(self.rotation_label)
        rotation_layout.addStretch()
        self.rotation_spin = QDoubleSpinBox()
        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setSingleStep(1.0)
        self.rotation_spin.setDecimals(2)
        self.rotation_spin.setFixedWidth(100)
        self.rotation_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.rotation_spin.setSuffix("°")
        self.rotation_spin.valueChanged.connect(lambda v: self.app_state.set("rotation_angle", v))
        rotation_layout.addWidget(self.rotation_spin)
        hole_layout.addLayout(rotation_layout)

        control_layout.addWidget(hole_group)

        # ---- Pattern Solver Engine ----
        solver_group = QGroupBox("Pattern Solver Engine")
        solver_layout = QVBoxLayout(solver_group)

        smode_row = QHBoxLayout()
        smode_row.addWidget(QLabel("Solver Mode:"))
        smode_row.addStretch()
        self.solver_mode_combo = QComboBox()
        self.solver_mode_combo.addItems(
            ["Area-Preserving", "Standard", "Relaxed (Lloyd/Force)", "Error-Diffused"]
        )
        self.solver_mode_combo.setFixedWidth(150)
        self.solver_mode_combo.setToolTip(
            "Area-Preserving: linear open area (d^2).\n"
            "Error-Diffused: Floyd-Steinberg / hex halftone diffusion.\n"
            "Relaxed: Lloyd CVT & repulsive force packing."
        )
        self.solver_mode_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("solver_mode", t)
        )
        smode_row.addWidget(self.solver_mode_combo)
        solver_layout.addLayout(smode_row)

        samp_row = QHBoxLayout()
        samp_row.addWidget(QLabel("Sampling:"))
        samp_row.addStretch()
        self.sampling_mode_combo = QComboBox()
        self.sampling_mode_combo.addItems(["Area Average", "Bilinear", "Point"])
        self.sampling_mode_combo.setFixedWidth(130)
        self.sampling_mode_combo.setToolTip("Area Average eliminates high-frequency spatial aliasing.")
        self.sampling_mode_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("sampling_mode", t)
        )
        samp_row.addWidget(self.sampling_mode_combo)
        solver_layout.addLayout(samp_row)

        self.area_prop_check = QCheckBox("Area-Proportional Hole Sizing (A ∝ d²)")
        self.area_prop_check.stateChanged.connect(
            lambda: self.app_state.set("area_proportional", self.area_prop_check.isChecked())
        )
        solver_layout.addWidget(self.area_prop_check)

        self.enforce_gap_check = QCheckBox("Enforce Min Gap (KD-Tree Solver)")
        self.enforce_gap_check.stateChanged.connect(
            lambda: self.app_state.set("enforce_min_gap", self.enforce_gap_check.isChecked())
        )
        solver_layout.addWidget(self.enforce_gap_check)

        gap_strat_row = QHBoxLayout()
        gap_strat_row.addWidget(QLabel("Conflict Strategy:"))
        gap_strat_row.addStretch()
        self.gap_strategy_combo = QComboBox()
        self.gap_strategy_combo.addItems(["Shrink", "Relax", "Prune"])
        self.gap_strategy_combo.setFixedWidth(110)
        self.gap_strategy_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("gap_resolution_strategy", t)
        )
        gap_strat_row.addWidget(self.gap_strategy_combo)
        solver_layout.addLayout(gap_strat_row)

        self.center_grid_check = QCheckBox("Center Grid on Panel")
        self.center_grid_check.stateChanged.connect(
            lambda: self.app_state.set("center_grid", self.center_grid_check.isChecked())
        )
        solver_layout.addWidget(self.center_grid_check)

        lloyd_row = QHBoxLayout()
        lloyd_row.addWidget(QLabel("Lloyd Iterations:"))
        lloyd_row.addStretch()
        self.lloyd_iters_spin = QSpinBox()
        self.lloyd_iters_spin.setRange(0, 25)
        self.lloyd_iters_spin.setFixedWidth(100)
        self.lloyd_iters_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.lloyd_iters_spin.setToolTip("CVT relaxation passes for Voronoi and Adaptive Stipple.")
        self.lloyd_iters_spin.valueChanged.connect(
            lambda v: self.app_state.set("lloyd_iterations", v)
        )
        lloyd_row.addWidget(self.lloyd_iters_spin)
        solver_layout.addLayout(lloyd_row)

        seed_row = QHBoxLayout()
        seed_row.addWidget(QLabel("Random Seed:"))
        seed_row.addStretch()
        self.random_seed_spin = QSpinBox()
        self.random_seed_spin.setRange(0, 9999999)
        self.random_seed_spin.setFixedWidth(100)
        self.random_seed_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.random_seed_spin.valueChanged.connect(lambda v: self.app_state.set("random_seed", v))
        seed_row.addWidget(self.random_seed_spin)
        solver_layout.addLayout(seed_row)

        dies_row = QHBoxLayout()
        dies_row.addWidget(QLabel("Discrete Dies:"))
        dies_row.addStretch()
        self.discrete_dies_edit = QLineEdit()
        self.discrete_dies_edit.setPlaceholderText("e.g. 0.125, 0.25, 0.5")
        self.discrete_dies_edit.setFixedWidth(140)
        self.discrete_dies_edit.setToolTip(
            "Optional comma-separated CNC punch diameters (in active Units). Leave blank for continuous."
        )
        self.discrete_dies_edit.editingFinished.connect(self._on_discrete_dies_edited)
        dies_row.addWidget(self.discrete_dies_edit)
        solver_layout.addLayout(dies_row)

        control_layout.addWidget(solver_group)
        control_layout.addStretch()

        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setWidget(control_container)
        self.control_dock.setWidget(control_scroll)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.control_dock)

    def _on_mapping_changed(self, mapping_type: str) -> None:
        self.app_state.set("mapping_type", mapping_type)
        self.power_row_widget.setVisible(mapping_type == "Power Law")

    def _on_shape_changed(self, shape_type: str) -> None:
        self.app_state.set("shape_type", shape_type)
        self.update_shape_controls_visibility()

    def _on_discrete_dies_edited(self) -> None:
        text = self.discrete_dies_edit.text().strip()
        if not text:
            self.app_state.set("discrete_diameters", [])
            return
        raw_vals = validate_discrete_diameters(text)
        inches_vals = [self._from_display_units(v) for v in raw_vals]
        self.app_state.set("discrete_diameters", validate_discrete_diameters(inches_vals))

    def update_shape_controls_visibility(self) -> None:
        """Update visibility of shape, grid, and solver-specific controls consistently."""
        grid_type = self.grid_combo.currentText()
        shape_type = self.shape_combo.currentText()
        is_voronoi = grid_type == "Voronoi"
        is_stipple = grid_type == "Adaptive Stipple"
        is_polar = grid_type == "Polar"
        is_moire = grid_type == "Moiré"
        is_polygon = (shape_type == "Polygon") and (not is_voronoi)
        is_custom = (shape_type == "Custom") and (not is_voronoi)

        self.sides_container.setVisible(is_polygon)
        self.custom_shape_widget.setVisible(is_custom)

        self.polar_widget.setVisible(is_polar)
        self.voronoi_widget.setVisible(is_voronoi or is_stipple)
        self.voronoi_scale_widget.setVisible(is_voronoi)
        self.moire_widget.setVisible(is_moire)

        show_grid_angle = not (is_voronoi or is_stipple)
        self.grid_rotation_spin.setVisible(show_grid_angle)
        self.grid_rot_label.setVisible(show_grid_angle)

        self.shape_label.setVisible(not is_voronoi)
        self.shape_combo.setVisible(not is_voronoi)
        self.rotation_label.setVisible(not is_voronoi)
        self.rotation_spin.setVisible(not is_voronoi)

        self.power_row_widget.setVisible(self.mapping_combo.currentText() == "Power Law")

    def toggle_voronoi_controls(self) -> None:
        """Backwards-compatible alias delegating to update_shape_controls_visibility."""
        self.update_shape_controls_visibility()

    def on_grid_type_changed(self, grid_type: str) -> None:
        self.app_state.set("grid_type", grid_type)
        self.update_shape_controls_visibility()

    def on_voronoi_min_scale_changed(self, value: float) -> None:
        cur_max = float(self.voronoi_max_scale_spin.value())
        if value > cur_max:
            value = cur_max
            with QSignalBlocker(self.voronoi_min_scale_spin):
                self.voronoi_min_scale_spin.setValue(value)
        self.app_state.set("voronoi_min_scale", value)

    def on_voronoi_max_scale_changed(self, value: float) -> None:
        cur_min = float(self.voronoi_min_scale_spin.value())
        if value < cur_min:
            value = cur_min
            with QSignalBlocker(self.voronoi_max_scale_spin):
                self.voronoi_max_scale_spin.setValue(value)
        self.app_state.set("voronoi_max_scale", value)

    def import_custom_svg_shape(self) -> None:
        """Safely import and validate a custom SVG hole shape."""
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Import Custom SVG Shape", "", "SVG Files (*.svg)"
        )
        if not file_name:
            return
        try:
            shape = parse_safe_svg_shape(file_name)
            shapes = list(self.app_state.get("custom_svg_shapes", []))
            shapes.append(shape)
            self.app_state.set("custom_svg_shapes", shapes[-32:], silent=True)
            self.app_state.set("selected_custom_shape", shape)
            self.custom_shape_label.setText(f"Shape: {shape.get('name', 'Custom')}")
            self.status_bar.showMessage(f"Imported custom shape: {shape.get('name', 'Custom')}")
        except Exception as exc:
            QMessageBox.critical(self, "SVG Import Error", f"Failed to import SVG shape: {exc}")

    # -----------------------------------------------------------------------
    # Menu Bar & Status Bar
    # -----------------------------------------------------------------------

    def create_menu_bar(self) -> None:
        """Create the application menu bar."""
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")

        open_action = QAction("Open Image", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)

        save_project_action = QAction("Save Project", self)
        save_project_action.setShortcut("Ctrl+S")
        save_project_action.triggered.connect(self.save_project)
        file_menu.addAction(save_project_action)

        load_project_action = QAction("Load Project", self)
        load_project_action.setShortcut("Ctrl+L")
        load_project_action.triggered.connect(self.load_project)
        file_menu.addAction(load_project_action)

        file_menu.addSeparator()

        export_svg_action = QAction("Export SVG", self)
        export_svg_action.setShortcut("Ctrl+Shift+S")
        export_svg_action.triggered.connect(self.export_svg)
        file_menu.addAction(export_svg_action)

        export_png_action = QAction("Export PNG", self)
        export_png_action.setShortcut("Ctrl+P")
        export_png_action.triggered.connect(self.export_png)
        file_menu.addAction(export_png_action)

        export_dxf_action = QAction("Export DXF", self)
        export_dxf_action.setShortcut("Ctrl+D")
        export_dxf_action.triggered.connect(self.export_dxf)
        file_menu.addAction(export_dxf_action)

        file_menu.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        edit_menu = menubar.addMenu("Edit")
        reset_action = QAction("Reset to Defaults", self)
        reset_action.setShortcut("Ctrl+R")
        reset_action.triggered.connect(self.reset_to_defaults)
        edit_menu.addAction(reset_action)

        view_menu = menubar.addMenu("View")
        toggle_controls_action = QAction("Toggle Controls", self)
        toggle_controls_action.setShortcut("Ctrl+T")
        toggle_controls_action.triggered.connect(self.toggle_control_panel)
        view_menu.addAction(toggle_controls_action)

        toggle_logs_action = QAction("Toggle Logs", self)
        toggle_logs_action.setShortcut("Ctrl+G")
        toggle_logs_action.triggered.connect(self.toggle_logs)
        view_menu.addAction(toggle_logs_action)

        help_menu = menubar.addMenu("Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

        docs_action = QAction("Open README", self)
        docs_action.triggered.connect(self.open_readme)
        help_menu.addAction(docs_action)

        diagnostics_action = QAction("Run Diagnostics", self)
        diagnostics_action.triggered.connect(self.run_diagnostics)
        help_menu.addAction(diagnostics_action)

        settings_menu = menubar.addMenu("Settings")
        theme_action = QAction("Theme && Preferences", self)
        theme_action.triggered.connect(self.open_settings_dialog)
        settings_menu.addAction(theme_action)

    def create_status_bar(self) -> None:
        """Create the status bar, progress bar, and log viewer dock."""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)

        self.project_path: str | None = None

        self.log_dock = QDockWidget("Logs", self)
        self.log_dock.setAllowedAreas(
            Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea
        )
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_dock.setWidget(self.log_view)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()

    # -----------------------------------------------------------------------
    # Safe Image Loading, Project Persistence & Display
    # -----------------------------------------------------------------------

    def open_image(self) -> None:
        """Open an image file with decompression-bomb and format protection."""
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp *.gif);;All Files (*)",
        )
        if not file_name:
            return
        try:
            img = self._safe_open_image(file_name)
            self.app_state.current_image = img
            self.auto_detect_panel_size()
            self.display_image(self.app_state.current_image, self.original_image_label)
            self.process_image()
            self.status_bar.showMessage(f"Loaded: {os.path.basename(file_name)}")
            self._last_image_path = file_name
            self._analytics_event("open_image")
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to load image: {exc}")
            self.progress_bar.setVisible(False)

    def _safe_open_image(self, path: str):
        """Delegate to core.security.safe_open_image for hardened image loading."""
        return safe_open_image(path)

    def auto_detect_panel_size(self) -> None:
        """Auto-detect panel dimensions (in inches) matching image aspect ratio, unit-safely."""
        if not self.app_state.current_image:
            return
        img_width, img_height = self.app_state.current_image.size
        if img_width <= 0 or img_height <= 0:
            return
        aspect_ratio = img_width / img_height

        if img_width < img_height:
            panel_width = 48.0
            panel_height = 48.0 / aspect_ratio
        elif img_width > img_height:
            panel_height = 48.0
            panel_width = 48.0 * aspect_ratio
        else:
            panel_width = 48.0
            panel_height = 48.0

        self.app_state.update_many(
            {"panel_width": panel_width, "panel_height": panel_height}, silent=True
        )
        with QSignalBlocker(self.width_spin), QSignalBlocker(self.height_spin):
            self.width_spin.setValue(self._get_distance("panel_width"))
            self.height_spin.setValue(self._get_distance("panel_height"))

    def display_image(self, pil_image, label: QLabel, maintain_aspect: bool = True) -> None:
        """Display a PIL image in a QLabel without locking minimum sizes upward."""
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")

        img_data = pil_image.tobytes()
        bytes_per_line = pil_image.width * 3
        qimage = QImage(
            img_data,
            pil_image.width,
            pil_image.height,
            bytes_per_line,
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(qimage)

        if label is self.final_image_label:
            self.original_pixmap = pixmap
            self.fit_to_window()
            return

        if label in (self.original_image_label, self.processed_image_label):
            parent = label.parentWidget()
            available_size = parent.size() if parent else label.size()
            target_w = max(120, int(available_size.width() * 0.9))
            target_h = max(100, int(available_size.height() * 0.85))
            aspect_mode = (
                Qt.AspectRatioMode.KeepAspectRatio
                if (maintain_aspect and self.app_state["aspect_ratio_locked"])
                else Qt.AspectRatioMode.IgnoreAspectRatio
            )
            scaled_pixmap = pixmap.scaled(
                QSize(target_w, target_h),
                aspect_mode,
                Qt.TransformationMode.SmoothTransformation,
            )
            label.setPixmap(scaled_pixmap)
        else:
            aspect_mode = (
                Qt.AspectRatioMode.KeepAspectRatio
                if (maintain_aspect and self.app_state["aspect_ratio_locked"])
                else Qt.AspectRatioMode.IgnoreAspectRatio
            )
            scaled_pixmap = pixmap.scaled(
                label.size(), aspect_mode, Qt.TransformationMode.SmoothTransformation
            )
            label.setPixmap(scaled_pixmap)

    def _get_user_data_dir(self, app_name: str = "Holio") -> str:
        return get_user_data_dir(app_name)

    def _session_config_path(self) -> str:
        return os.path.join(self._get_user_data_dir("Holio"), "session.json")

    def _project_filter(self) -> str:
        return "Holio Project (*.holio.json);;JSON (*.json);;All Files (*)"

    def save_project(self) -> None:
        """Atomically save current validated project state to JSON."""
        self.validate_and_clamp_state()
        project = {
            "state": self.app_state._data,
            "image_path": self._last_image_path,
            "version": "2.0",
        }
        try:
            file_name, _ = QFileDialog.getSaveFileName(
                self, "Save Project", "project.holio.json", self._project_filter()
            )
            if not file_name:
                return
            payload_str = json.dumps(project, indent=2, allow_nan=False)
            atomic_write_text(file_name, payload_str)
            self.project_path = file_name
            self.status_bar.showMessage(f"Saved project: {os.path.basename(file_name)}")
            atomic_write_text(
                self._session_config_path(), payload_str, restrict_permissions=True
            )
        except Exception as exc:
            QMessageBox.critical(self, "Save Project Error", f"Failed to save project: {exc}")

    def load_project(self) -> None:
        """Safely load and validate a project JSON file."""
        try:
            file_name, _ = QFileDialog.getOpenFileName(
                self, "Load Project", "", self._project_filter()
            )
            if not file_name:
                return
            self._load_project_from_path(file_name)
            self.project_path = file_name
            self.status_bar.showMessage(f"Loaded project: {os.path.basename(file_name)}")
        except Exception as exc:
            QMessageBox.critical(self, "Load Project Error", f"Failed to load project: {exc}")

    def _load_project_from_path(self, path: str) -> None:
        raw_payload = safe_load_json(path)
        validated = validate_project_payload(raw_payload, DEFAULT_APP_STATE)

        self.app_state.update_many(validated["state"], silent=True)
        self.validate_and_clamp_state()
        self._sync_controls_from_state()
        self.apply_theme(self.app_state.get("theme", "Light"))

        img_path = validated.get("image_path")
        if img_path and os.path.isfile(img_path):
            self.app_state.current_image = self._safe_open_image(img_path)
            self._last_image_path = img_path
            self.display_image(self.app_state.current_image, self.original_image_label)
            self.process_image()
        elif self.app_state.current_image is not None:
            self.process_image()

    def load_last_session(self) -> None:
        """Load last session from per-user config if available."""
        try:
            path = self._session_config_path()
            if os.path.isfile(path):
                self._load_project_from_path(path)
        except Exception as exc:
            logging.warning("Could not restore last session: %s", sanitize_log_text(exc))

    # -----------------------------------------------------------------------
    # Background Processing & Solver Thread Orchestration
    # -----------------------------------------------------------------------

    class _ProcessWorker(QObject):
        finished = pyqtSignal(int, object)
        error = pyqtSignal(int, str)

        def __init__(self, req_id: int, processor: ImageProcessor, image, params: dict[str, Any]):
            super().__init__()
            self.req_id = req_id
            self.processor = processor
            self.image = image
            self.params = params

        def run(self) -> None:
            try:
                processed = self.processor.process_image(self.image, **self.params)
                self.finished.emit(self.req_id, processed)
            except Exception as exc:
                self.error.emit(self.req_id, str(exc))

    class _GenWorker(QObject):
        finished = pyqtSignal(int, object)
        error = pyqtSignal(int, str)

        def __init__(
            self,
            req_id: int,
            generator: HoleGenerator,
            image,
            config: SolverConfig,
            cancel_event: threading.Event,
        ):
            super().__init__()
            self.req_id = req_id
            self.generator = generator
            self.image = image
            self.config = config
            self.cancel_event = cancel_event

        def run(self) -> None:
            try:
                result = self.generator.solve(
                    self.image, self.config, cancel_event=self.cancel_event
                )
                self.finished.emit(self.req_id, result)
            except Exception as exc:
                self.error.emit(self.req_id, str(exc))

    def _register_worker(self, thread: QThread, worker: QObject) -> None:
        pair = (thread, worker)
        self._active_workers.add(pair)

        def _cleanup():
            self._active_workers.discard(pair)
            worker.deleteLater()
            thread.deleteLater()

        thread.finished.connect(_cleanup)

    def process_image(self) -> None:
        """Process the current image immediately in a managed background thread."""
        self._process_timer.stop()
        if not self.app_state.current_image:
            return
        try:
            self.run_processing_in_background()
        except Exception as exc:
            QMessageBox.critical(self, "Processing Error", f"Failed to start processing: {exc}")

    def run_processing_in_background(self) -> None:
        self.validate_and_clamp_state()
        self.display_image(self.app_state.current_image, self.original_image_label)
        params = dict(self.app_state._data)

        if hasattr(self, "progress_bar") and self.progress_bar:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
        self.status_bar.showMessage("Processing image...")

        self._proc_request_id += 1
        req_id = self._proc_request_id

        thread = QThread()
        worker = self._ProcessWorker(
            req_id, self.image_processor, self.app_state.current_image.copy(), params
        )
        worker.moveToThread(thread)
        self._register_worker(thread, worker)

        thread.started.connect(worker.run)
        worker.finished.connect(self._on_processing_finished)
        worker.error.connect(self._on_processing_error)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread.start()

    def _on_processing_finished(self, req_id: int, processed) -> None:
        if req_id != self._proc_request_id:
            return  # Ignore stale result superseded by a newer edit
        if hasattr(self, "progress_bar") and self.progress_bar:
            self.progress_bar.setVisible(False)
        self.status_bar.showMessage("Processing complete")
        self.app_state.processed_image = processed
        self.display_image(processed, self.processed_image_label)
        self.generate_holes()

    def _on_processing_error(self, req_id: int, message: str) -> None:
        if req_id != self._proc_request_id:
            return
        if hasattr(self, "progress_bar") and self.progress_bar:
            self.progress_bar.setVisible(False)
        self.status_bar.showMessage(f"Processing failed: {message}")
        QMessageBox.critical(self, "Processing Error", f"Failed to process image: {message}")

    def generate_holes(self) -> None:
        """Start pattern solving in a managed background thread with cancellation."""
        self._generate_timer.stop()
        if not self.app_state.processed_image:
            return
        try:
            self.validate_and_clamp_state()
            num_cols, num_rows, horizontal_spacing, vertical_spacing = (
                self.calculate_grid_dimensions()
            )
            if not self.validate_hole_constraints(interactive=False):
                return
            self.run_generation_in_background(
                num_cols, num_rows, horizontal_spacing, vertical_spacing
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Generation Error", f"Failed to start hole generation: {exc}"
            )

    def _build_solver_config(
        self, horizontal_spacing: float, vertical_spacing: float
    ) -> SolverConfig:
        s = self.app_state
        return SolverConfig(
            physical_width=float(s["panel_width"]),
            physical_height=float(s["panel_height"]),
            horizontal_spacing=float(horizontal_spacing),
            vertical_spacing=float(vertical_spacing),
            grid_type=str(s["grid_type"]),
            min_d=float(s["min_d"]),
            max_d=float(s["max_d"]),
            min_gap=float(s["min_gap"]),
            border_distance=float(s["border_distance"]),
            include_partial=bool(s["include_partial"]),
            mapping_type=str(s["mapping_type"]),
            invert_mapping=(s["larger_for"] == "Lighter areas"),
            power_exponent=float(s["power_exponent"]),
            dark_percent=float(s["dark_percent"]),
            light_percent=float(s["light_percent"]),
            threshold_grayscale=int(s["threshold_grayscale"]),
            fill_percent=float(s.get("fill_percent", 100.0)),
            shape_type=str(s["shape_type"]),
            num_sides=int(s["num_sides"]),
            rotation_angle=float(s["rotation_angle"]),
            selected_custom_shape=s.get("selected_custom_shape"),
            grid_rotation_degrees=float(s.get("grid_rotation_degrees", 0.0)),
            num_rings=int(s["num_rings"]),
            angular_steps=int(s["angular_steps"]),
            polar_center_x=float(s["polar_center_x"]),
            polar_center_y=float(s["polar_center_y"]),
            voronoi_seeds=int(s["voronoi_seeds"]),
            voronoi_min_scale=float(s["voronoi_min_scale"]),
            voronoi_max_scale=float(s["voronoi_max_scale"]),
            cellsize=None,
            moire_frequency1=int(s.get("moire_frequency1", 50)),
            moire_frequency2=int(s.get("moire_frequency2", 52)),
            moire_angle1=float(s.get("moire_angle1", 0.0)),
            moire_angle2=float(s.get("moire_angle2", 5.0)),
            moire_blend_mode=str(s.get("moire_blend_mode", "Multiply")),
            solver_mode=str(s.get("solver_mode", "Area-Preserving")),
            sampling_mode=str(s.get("sampling_mode", "Area Average")),
            area_proportional=bool(s.get("area_proportional", True)),
            enforce_min_gap=bool(s.get("enforce_min_gap", True)),
            gap_resolution_strategy=str(s.get("gap_resolution_strategy", "Shrink")),
            center_grid=bool(s.get("center_grid", True)),
            lloyd_iterations=int(s.get("lloyd_iterations", 3)),
            random_seed=int(s.get("random_seed", 42)),
            discrete_diameters=list(s.get("discrete_diameters", [])),
        )

    def run_generation_in_background(
        self, num_cols: int, num_rows: int, horizontal_spacing: float, vertical_spacing: float
    ) -> None:
        if hasattr(self, "progress_bar") and self.progress_bar:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
        self.status_bar.showMessage("Solving perforation pattern...")

        # Cooperatively cancel any previous in-flight solve
        if self._gen_cancel_event is not None:
            self._gen_cancel_event.set()
        cancel_ev = threading.Event()
        self._gen_cancel_event = cancel_ev

        self._gen_request_id += 1
        req_id = self._gen_request_id
        config = self._build_solver_config(horizontal_spacing, vertical_spacing)

        thread = QThread()
        worker = self._GenWorker(
            req_id,
            self.hole_generator,
            self.app_state.processed_image.copy(),
            config,
            cancel_ev,
        )
        worker.moveToThread(thread)
        self._register_worker(thread, worker)

        thread.started.connect(worker.run)
        worker.finished.connect(self._on_generation_finished)
        worker.error.connect(self._on_generation_error)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread.start()

    def _on_generation_finished(self, req_id: int, result) -> None:
        if req_id != self._gen_request_id:
            return
        if hasattr(self, "progress_bar") and self.progress_bar:
            self.progress_bar.setVisible(False)

        self.app_state.holes_data = result.holes
        self.app_state.last_metrics = result.metrics
        self.create_preview()

        m: SolverMetrics = result.metrics
        unit_lbl = "mm" if self._is_mm() else '"'
        gap_str = (
            f"{self._to_display_units(m.min_achieved_gap):.3f}{unit_lbl}"
            if m.min_achieved_gap is not None
            else "N/A"
        )
        cut_str = f"{self._to_display_units(m.total_cut_length):.1f}{unit_lbl}"
        warn_suffix = f" | {result.warnings[0]}" if result.warnings else ""
        self.status_bar.showMessage(
            f"{m.hole_count:,} holes | Open Area: {m.open_area_percent:.1f}% | "
            f"Min Gap: {gap_str} | Overlaps: {m.overlap_count} | "
            f"Cut: {cut_str} | {m.solve_time_ms:.0f} ms{warn_suffix}"
        )

    def _on_generation_error(self, req_id: int, message: str) -> None:
        if req_id != self._gen_request_id:
            return
        if hasattr(self, "progress_bar") and self.progress_bar:
            self.progress_bar.setVisible(False)
        self.status_bar.showMessage(f"Pattern solve error: {message}")
        QMessageBox.critical(self, "Generation Error", f"Failed to generate holes: {message}")

    def calculate_grid_dimensions(self) -> tuple[int, int, float, float]:
        """Calculate nominal grid dimensions and pitch based on current settings."""
        physical_width = float(self.app_state["panel_width"])
        physical_height = float(self.app_state["panel_height"])
        grid_type = self.app_state["grid_type"]
        cellsize = max(float(self.app_state["max_d"]) + float(self.app_state["min_gap"]), 0.01)

        if grid_type in ("Hexagonal", "Triangular"):
            horizontal_spacing = cellsize
            vertical_spacing = cellsize * math.sqrt(3.0) / 2.0
        elif grid_type == "Polar":
            return (
                int(self.app_state["angular_steps"]),
                int(self.app_state["num_rings"]),
                cellsize,
                cellsize,
            )
        elif grid_type in ("Voronoi", "Adaptive Stipple"):
            return 1, 1, cellsize, cellsize
        else:
            horizontal_spacing = cellsize
            vertical_spacing = cellsize

        num_cols = max(1, int(physical_width // horizontal_spacing) + 1)
        num_rows = max(1, int(physical_height // vertical_spacing) + 1)
        return num_cols, num_rows, horizontal_spacing, vertical_spacing

    def create_preview(self) -> None:
        """Render the perforation pattern preview (and clear cleanly when 0 holes)."""
        if not self.app_state.holes_data:
            self.original_pixmap = None
            self.final_image_label.clear()
            self.final_image_label.setText("No holes generated for current settings.")
            return

        try:
            panel_w_in = float(self.app_state["panel_width"])
            panel_h_in = float(self.app_state["panel_height"])
            if panel_w_in <= 0 or panel_h_in <= 0:
                return
            panel_aspect = panel_w_in / panel_h_in

            available_size = self.final_image_scroll.size()
            avail_w = max(400, available_size.width())
            avail_h = max(300, available_size.height())

            target_long_edge = min(max(avail_w, avail_h) * 2, 2400)
            if panel_aspect >= 1.0:
                display_width = int(target_long_edge)
                display_height = max(1, int(round(display_width / panel_aspect)))
            else:
                display_height = int(target_long_edge)
                display_width = max(1, int(round(display_height * panel_aspect)))

            png_img = self.exporters.create_png_export(
                self.app_state.holes_data,
                panel_w_in,
                panel_h_in,
                display_width,
                display_height,
                supersample_factor=2,
            )
            self.display_image(png_img, self.final_image_label)
        except Exception as exc:
            QMessageBox.warning(self, "Preview Error", f"Failed to create preview: {exc}")

    # -----------------------------------------------------------------------
    # Exports (Atomic Writes + Active Unit Support)
    # -----------------------------------------------------------------------

    def export_svg(self) -> None:
        """Atomically export vector SVG in the active unit system."""
        if not self.app_state.holes_data:
            QMessageBox.warning(self, "Export Error", "No holes to export. Process an image first.")
            return

        file_name, _ = QFileDialog.getSaveFileName(
            self, "Export SVG", "perforation.svg", "SVG Files (*.svg)"
        )
        if not file_name:
            return
        try:
            svg_bytes = self.exporters.get_svg_bytes(
                self.app_state.holes_data,
                float(self.app_state["panel_width"]),
                float(self.app_state["panel_height"]),
                units=self.app_state.get("units", "Inches"),
            )
            atomic_write_bytes(file_name, svg_bytes)
            self.status_bar.showMessage(f"Exported SVG: {os.path.basename(file_name)}")
            QMessageBox.information(self, "Export Complete", "SVG exported successfully!")
            self._analytics_event("export_svg")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export SVG: {exc}")

    def export_png(self) -> None:
        """Atomically export anti-aliased PNG with memory-bounded supersampling."""
        if not self.app_state.holes_data:
            QMessageBox.warning(self, "Export Error", "No holes to export. Process an image first.")
            return

        presets = [
            ("Web (1920 long edge, AAx2)", 1920, 2),
            ("4K (3840 long edge, AAx3)", 3840, 3),
            ("8K (7680 long edge, AAx2)", 7680, 2),
            ("Custom...", -1, 2),
        ]
        items = [p[0] for p in presets]
        preset_item, ok = QInputDialog.getItem(self, "PNG Preset", "Choose preset", items, 1, False)
        if not ok:
            return
        chosen = presets[items.index(preset_item)]
        long_edge, supersample = chosen[1], chosen[2]
        if long_edge == -1:
            val, ok2 = QInputDialog.getInt(
                self, "Custom long edge", "Pixels", 3000, 64, 12000, 1
            )
            if not ok2:
                return
            long_edge = val

        file_name, _ = QFileDialog.getSaveFileName(
            self, "Export PNG", "perforation.png", "PNG Files (*.png)"
        )
        if not file_name:
            return
        try:
            panel_w_in = float(self.app_state["panel_width"])
            panel_h_in = float(self.app_state["panel_height"])
            aspect = panel_w_in / panel_h_in if panel_h_in > 0 else 1.0
            if aspect >= 1.0:
                width_px = long_edge
                height_px = max(1, int(round(width_px / aspect)))
            else:
                height_px = long_edge
                width_px = max(1, int(round(height_px * aspect)))

            png_bytes = self.exporters.get_png_bytes(
                self.app_state.holes_data,
                panel_w_in,
                panel_h_in,
                width_px,
                height_px,
                supersample_factor=supersample,
            )
            atomic_write_bytes(file_name, png_bytes)
            self.status_bar.showMessage(f"Exported PNG: {os.path.basename(file_name)}")
            QMessageBox.information(self, "Export Complete", "PNG exported successfully!")
            self._analytics_event("export_png")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export PNG: {exc}")

    def export_dxf(self) -> None:
        """Atomically export CNC-ready DXF R2018 in the active unit system."""
        if not self.app_state.holes_data:
            QMessageBox.warning(self, "Export Error", "No holes to export. Process an image first.")
            return

        precision, okp = QInputDialog.getInt(self, "DXF Precision", "Decimal places", 4, 0, 8, 1)
        if not okp:
            return
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Export DXF", "perforation.dxf", "DXF Files (*.dxf)"
        )
        if not file_name:
            return
        try:
            dxf_bytes = self.exporters.get_dxf_bytes(
                self.app_state.holes_data,
                float(self.app_state["panel_width"]),
                float(self.app_state["panel_height"]),
                precision=precision,
                units=self.app_state.get("units", "Inches"),
            )
            atomic_write_bytes(file_name, dxf_bytes)
            self.status_bar.showMessage(f"Exported DXF: {os.path.basename(file_name)}")
            QMessageBox.information(self, "Export Complete", "DXF exported successfully!")
            self._analytics_event("export_dxf")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export DXF: {exc}")

    # -----------------------------------------------------------------------
    # Control Handlers & State Dispatch
    # -----------------------------------------------------------------------

    def update_brightness(self, value: int) -> None:
        self.app_state.set("brightness", value / 100.0)

    def update_contrast(self, value: int) -> None:
        self.app_state.set("contrast", value / 100.0)

    def update_sharpness(self, value: int) -> None:
        self.app_state.set("sharpness", value / 100.0)

    def update_saturation(self, value: int) -> None:
        self.app_state.set("saturation", value / 100.0)

    def update_fill_percent(self, value: int) -> None:
        val = clamp_finite_float(value, 100.0, 0.0, 100.0)
        self.hole_generator.fill_percent_value = val
        self.app_state.set("fill_percent", val)

    def toggle_edge_detection(self) -> None:
        enabled = self.edge_detection_check.isChecked()
        self.edge_params_widget.setVisible(enabled)
        self.app_state.set("apply_edge_detection", enabled)

    def toggle_unsharp(self) -> None:
        enabled = self.unsharp_check.isChecked()
        self.unsharp_params_widget.setVisible(enabled)
        self.app_state.set("apply_unsharp", enabled)

    def toggle_emboss(self) -> None:
        enabled = self.emboss_check.isChecked()
        self.emboss_params_widget.setVisible(enabled)
        self.app_state.set("apply_emboss", enabled)

    def toggle_noise_reduction(self) -> None:
        enabled = self.noise_check.isChecked()
        self.noise_params_widget.setVisible(enabled)
        self.app_state.set("apply_noise_reduction", enabled)

    def on_units_changed(self, units: str) -> None:
        """Switch display units cleanly without corrupting stored inch dimensions."""
        self.app_state.set("units", units, silent=True)
        suffix = "mm" if units == "mm" else '"'
        distance_widgets = [
            (self.width_spin, "panel_width"),
            (self.height_spin, "panel_height"),
            (self.border_spin, "border_distance"),
            (self.min_d_spin, "min_d"),
            (self.max_d_spin, "max_d"),
            (self.min_gap_spin, "min_gap"),
        ]
        for spin, key in distance_widgets:
            with QSignalBlocker(spin):
                spin.setSuffix(suffix)
                spin.setValue(self._get_distance(key))

        # Refresh discrete dies text in new units
        dies = self.app_state.get("discrete_diameters", [])
        with QSignalBlocker(self.discrete_dies_edit):
            if dies:
                self.discrete_dies_edit.setText(
                    ", ".join(f"{self._to_display_units(d):.4g}" for d in dies)
                )
            else:
                self.discrete_dies_edit.setText("")

    def toggle_aspect_lock(self) -> None:
        locked = self.aspect_lock_button.isChecked()
        self.app_state.set("aspect_ratio_locked", locked, silent=True)
        self.aspect_lock_button.setText("Lock Aspect" if locked else "Unlock Aspect")

        if self.app_state.current_image:
            self.display_image(self.app_state.current_image, self.original_image_label)
        if self.app_state.processed_image:
            self.display_image(self.app_state.processed_image, self.processed_image_label)
        if self.app_state.holes_data:
            self.create_preview()

    # Unit conversion helpers (all internal state is Inches)
    def _is_mm(self) -> bool:
        return self.app_state.get("units", "Inches") == "mm"

    def _to_display_units(self, inches_value: float) -> float:
        return inches_value * 25.4 if self._is_mm() else inches_value

    def _from_display_units(self, display_value: float) -> float:
        return display_value / 25.4 if self._is_mm() else display_value

    def _get_distance(self, key: str) -> float:
        return self._to_display_units(float(self.app_state.get(key, 0.0)))

    def _set_distance(self, key: str, display_value: float) -> None:
        self.app_state.set(key, float(self._from_display_units(display_value)))

    def _on_state_key_changed(self, key: str) -> None:
        """Route each state change cleanly to image processing or hole solving (debounced)."""
        if key in _DISPLAY_ONLY_KEYS:
            return
        if not self.app_state.current_image:
            return
        if key in _IMAGE_PROCESSING_KEYS:
            self._generate_timer.stop()
            self._process_timer.start()
        elif self.app_state.processed_image is not None:
            self._generate_timer.start()

    def on_state_changed(self) -> None:
        """Backwards-compatible slot."""
        self.validate_and_clamp_state()
        if self.app_state.current_image and self.app_state.processed_image:
            self._generate_timer.start()

    def _sync_controls_from_state(self) -> None:
        """Synchronize all UI widgets from AppState with signals blocked (unit-safe)."""
        s = self.app_state

        with QSignalBlocker(self.units_combo):
            self.units_combo.setCurrentText(s.get("units", "Inches"))
        suffix = "mm" if self._is_mm() else '"'

        distance_map = [
            (self.width_spin, "panel_width"),
            (self.height_spin, "panel_height"),
            (self.border_spin, "border_distance"),
            (self.min_d_spin, "min_d"),
            (self.max_d_spin, "max_d"),
            (self.min_gap_spin, "min_gap"),
        ]
        for spin, key in distance_map:
            with QSignalBlocker(spin):
                spin.setSuffix(suffix)
                spin.setValue(self._get_distance(key))

        with QSignalBlocker(self.aspect_lock_button):
            locked = bool(s.get("aspect_ratio_locked", True))
            self.aspect_lock_button.setChecked(locked)
            self.aspect_lock_button.setText("Lock Aspect" if locked else "Unlock Aspect")

        # Image adjustments
        for slider, key in [
            (self.brightness_slider, "brightness"),
            (self.contrast_slider, "contrast"),
            (self.sharpness_slider, "sharpness"),
            (self.saturation_slider, "saturation"),
            (self.edge_strength_slider, "edge_detection_strength"),
            (self.noise_strength_slider, "noise_reduction_strength"),
        ]:
            with QSignalBlocker(slider):
                slider.setValue(int(round(float(s.get(key, 1.0)) * 100)))

        with QSignalBlocker(self.blur_spin):
            self.blur_spin.setValue(float(s.get("blur_radius", 0.0)))
        with QSignalBlocker(self.gamma_spin):
            self.gamma_spin.setValue(float(s.get("gamma", 1.0)))

        # Filters
        with QSignalBlocker(self.equalize_check):
            self.equalize_check.setChecked(bool(s.get("apply_equalize", False)))

        with QSignalBlocker(self.edge_detection_check):
            edge_on = bool(s.get("apply_edge_detection", False))
            self.edge_detection_check.setChecked(edge_on)
            self.edge_params_widget.setVisible(edge_on)
        with QSignalBlocker(self.edge_type_combo):
            self.edge_type_combo.setCurrentText(s.get("edge_detection_type", "Sobel"))

        with QSignalBlocker(self.unsharp_check):
            unsharp_on = bool(s.get("apply_unsharp", False))
            self.unsharp_check.setChecked(unsharp_on)
            self.unsharp_params_widget.setVisible(unsharp_on)
        with QSignalBlocker(self.unsharp_radius_spin):
            self.unsharp_radius_spin.setValue(float(s.get("unsharp_radius", 2.0)))
        with QSignalBlocker(self.unsharp_percent_spin):
            self.unsharp_percent_spin.setValue(int(s.get("unsharp_percent", 150)))
        with QSignalBlocker(self.unsharp_threshold_spin):
            self.unsharp_threshold_spin.setValue(int(s.get("unsharp_threshold", 3)))

        with QSignalBlocker(self.emboss_check):
            emboss_on = bool(s.get("apply_emboss", False))
            self.emboss_check.setChecked(emboss_on)
            self.emboss_params_widget.setVisible(emboss_on)
        with QSignalBlocker(self.emboss_strength_spin):
            self.emboss_strength_spin.setValue(float(s.get("emboss_strength", 0.5)))
        with QSignalBlocker(self.emboss_dir_combo):
            self.emboss_dir_combo.setCurrentText(s.get("emboss_direction", "North"))

        with QSignalBlocker(self.noise_check):
            noise_on = bool(s.get("apply_noise_reduction", False))
            self.noise_check.setChecked(noise_on)
            self.noise_params_widget.setVisible(noise_on)
        with QSignalBlocker(self.noise_type_combo):
            self.noise_type_combo.setCurrentText(s.get("noise_reduction_type", "Median"))

        # Hole & Grid settings
        with QSignalBlocker(self.grid_combo):
            self.grid_combo.setCurrentText(s.get("grid_type", "Square"))
        with QSignalBlocker(self.larger_for_combo):
            self.larger_for_combo.setCurrentText(s.get("larger_for", "Darker areas"))
        with QSignalBlocker(self.mapping_combo):
            self.mapping_combo.setCurrentText(s.get("mapping_type", "Linear"))
        with QSignalBlocker(self.power_spin):
            self.power_spin.setValue(float(s.get("power_exponent", 2.0)))
        with QSignalBlocker(self.dark_clip_spin):
            self.dark_clip_spin.setValue(float(s.get("dark_percent", 5.0)))
        with QSignalBlocker(self.light_clip_spin):
            self.light_clip_spin.setValue(float(s.get("light_percent", 5.0)))
        with QSignalBlocker(self.threshold_spin):
            self.threshold_spin.setValue(int(s.get("threshold_grayscale", 0)))
        with QSignalBlocker(self.include_partial_check):
            self.include_partial_check.setChecked(bool(s.get("include_partial", False)))
        with QSignalBlocker(self.shape_combo):
            self.shape_combo.setCurrentText(s.get("shape_type", "Circle"))
        with QSignalBlocker(self.sides_spin):
            self.sides_spin.setValue(int(s.get("num_sides", 6)))
        with QSignalBlocker(self.rotation_spin):
            self.rotation_spin.setValue(float(s.get("rotation_angle", 0.0)))
        with QSignalBlocker(self.grid_rotation_spin):
            self.grid_rotation_spin.setValue(float(s.get("grid_rotation_degrees", 0.0)))
        with QSignalBlocker(self.fill_slider):
            fill_v = int(round(float(s.get("fill_percent", 100.0))))
            self.fill_slider.setValue(fill_v)
            self.hole_generator.fill_percent_value = float(fill_v)

        custom_shape = s.get("selected_custom_shape")
        self.custom_shape_label.setText(
            f"Shape: {custom_shape.get('name', 'Custom')}" if isinstance(custom_shape, dict) else "Shape: None"
        )

        # Polar / Voronoi / Moiré
        with QSignalBlocker(self.polar_rings_spin):
            self.polar_rings_spin.setValue(int(s.get("num_rings", 20)))
        with QSignalBlocker(self.polar_rays_spin):
            self.polar_rays_spin.setValue(int(s.get("angular_steps", 36)))
        with QSignalBlocker(self.polar_center_x_spin):
            self.polar_center_x_spin.setValue(float(s.get("polar_center_x", 0.5)))
        with QSignalBlocker(self.polar_center_y_spin):
            self.polar_center_y_spin.setValue(float(s.get("polar_center_y", 0.5)))

        with QSignalBlocker(self.voronoi_seeds_spin):
            self.voronoi_seeds_spin.setValue(int(s.get("voronoi_seeds", 2500)))
        with QSignalBlocker(self.voronoi_min_scale_spin):
            self.voronoi_min_scale_spin.setValue(float(s.get("voronoi_min_scale", 0.3)))
        with QSignalBlocker(self.voronoi_max_scale_spin):
            self.voronoi_max_scale_spin.setValue(float(s.get("voronoi_max_scale", 0.8)))

        with QSignalBlocker(self.moire_freq1_spin):
            self.moire_freq1_spin.setValue(int(s.get("moire_frequency1", 50)))
        with QSignalBlocker(self.moire_freq2_spin):
            self.moire_freq2_spin.setValue(int(s.get("moire_frequency2", 52)))
        with QSignalBlocker(self.moire_angle1_spin):
            self.moire_angle1_spin.setValue(float(s.get("moire_angle1", 0.0)))
        with QSignalBlocker(self.moire_angle2_spin):
            self.moire_angle2_spin.setValue(float(s.get("moire_angle2", 5.0)))
        with QSignalBlocker(self.moire_blend_combo):
            self.moire_blend_combo.setCurrentText(s.get("moire_blend_mode", "Multiply"))

        # Solver Engine controls
        with QSignalBlocker(self.solver_mode_combo):
            self.solver_mode_combo.setCurrentText(s.get("solver_mode", "Area-Preserving"))
        with QSignalBlocker(self.sampling_mode_combo):
            self.sampling_mode_combo.setCurrentText(s.get("sampling_mode", "Area Average"))
        with QSignalBlocker(self.area_prop_check):
            self.area_prop_check.setChecked(bool(s.get("area_proportional", True)))
        with QSignalBlocker(self.enforce_gap_check):
            self.enforce_gap_check.setChecked(bool(s.get("enforce_min_gap", True)))
        with QSignalBlocker(self.gap_strategy_combo):
            self.gap_strategy_combo.setCurrentText(s.get("gap_resolution_strategy", "Shrink"))
        with QSignalBlocker(self.center_grid_check):
            self.center_grid_check.setChecked(bool(s.get("center_grid", True)))
        with QSignalBlocker(self.lloyd_iters_spin):
            self.lloyd_iters_spin.setValue(int(s.get("lloyd_iterations", 3)))
        with QSignalBlocker(self.random_seed_spin):
            self.random_seed_spin.setValue(int(s.get("random_seed", 42)))

        dies = s.get("discrete_diameters", [])
        with QSignalBlocker(self.discrete_dies_edit):
            if dies:
                self.discrete_dies_edit.setText(
                    ", ".join(f"{self._to_display_units(d):.4g}" for d in dies)
                )
            else:
                self.discrete_dies_edit.setText("")

        self.update_shape_controls_visibility()

    def reset_to_defaults(self) -> None:
        """Reset ALL image, hole, panel, and solver settings cleanly to defaults."""
        current_theme = self.app_state.get("theme", "Light")
        analytics = self.app_state.get("analytics_enabled", False)
        self.app_state.reset()
        self.app_state.update_many(
            {"theme": current_theme, "analytics_enabled": analytics}, silent=True
        )
        self._sync_controls_from_state()

        if self.app_state.current_image:
            self.auto_detect_panel_size()
            self.process_image()

        self.status_bar.showMessage("Reset all settings to defaults")

    # -----------------------------------------------------------------------
    # View, Help, Theme, Diagnostics & Clean Shutdown
    # -----------------------------------------------------------------------

    def toggle_control_panel(self) -> None:
        self.control_dock.setVisible(not self.control_dock.isVisible())

    def toggle_logs(self) -> None:
        """Toggle logs dock and safely load only the tail of holio.log."""
        if self.log_dock.isVisible():
            self.log_dock.hide()
            return
        try:
            log_path = os.path.join(self._get_user_data_dir("Holio"), "holio.log")
            if os.path.isfile(log_path):
                self.log_view.setPlainText(read_log_tail(log_path))
            else:
                self.log_view.setPlainText("No log file found yet.")
        except Exception as exc:
            self.log_view.setPlainText(f"Error loading logs: {exc}")
        self.log_dock.show()

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Holio",
            "Holio converts images into manufacturing-grade perforation patterns.\n\n"
            "Key features:\n"
            "- Image adjustments and filters (Sobel, Laplacian, Canny, Emboss, Noise Reduction).\n"
            "- Upgraded Pattern Solver Engine: vectorized area-averaged sampling, area-proportional sizing,\n"
            "  serpentine error diffusion, Lloyd-relaxed bounded Voronoi CVT, Adaptive Stipple,\n"
            "  and KD-tree min-gap collision enforcement.\n"
            "- Hardened I/O & Exports: SVG (with viewBox & units), supersampled PNG, DXF R2018.\n\n"
            "Version 2.0\nBuilt with PyQt6",
        )

    def open_readme(self) -> None:
        """Open README.md safely after verifying canonical directory containment."""
        base_path = _get_app_base_path()
        readme_path = os.path.join(base_path, "README.md")
        if os.path.isfile(readme_path) and is_path_within_directory(readme_path, base_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.realpath(readme_path)))
        else:
            QMessageBox.information(self, "README", "README.md not found next to the application.")

    def closeEvent(self, event) -> None:
        """Cleanly cancel and join all background worker threads before exiting."""
        self._process_timer.stop()
        self._generate_timer.stop()
        # Mark in-flight results stale so a late finish cannot start a new solve after close.
        self._proc_request_id += 1
        self._gen_request_id += 1
        if self._gen_cancel_event is not None:
            self._gen_cancel_event.set()
        for thread, _worker in list(self._active_workers):
            try:
                thread.quit()
                thread.wait(3000)
            except Exception:
                pass
        if self._fullscreen_window is not None:
            try:
                self._fullscreen_window.close()
            except Exception:
                pass
        event.accept()

    def apply_theme(self, theme: str) -> None:
        if theme == "Dark":
            self.setStyleSheet(
                """
                QMainWindow, QWidget, QDialog { background: #1e1e1e; color: #e6e6e6; }
                QGroupBox { border: 1px solid #444; margin-top: 8px; padding-top: 6px; color: #e6e6e6; }
                QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
                QLabel, QCheckBox { color: #e6e6e6; background: transparent; }
                QPushButton, QToolButton {
                    background: #333; color: #eee; border: 1px solid #555; padding: 4px 8px; border-radius: 3px;
                }
                QPushButton:hover, QToolButton:hover { background: #444; }
                QPushButton:checked { background: #2d5a88; }
                QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit {
                    background: #2b2b2b; color: #f0f0f0; border: 1px solid #555; padding: 2px 4px;
                }
                QComboBox QAbstractItemView {
                    background: #2b2b2b; color: #f0f0f0; selection-background-color: #2d5a88;
                }
                QMenuBar, QMenu { background: #252525; color: #eee; }
                QMenu::item:selected { background: #2d5a88; }
                QDockWidget::title { background: #2b2b2b; color: #eee; padding: 4px; }
                QStatusBar { background: #252525; color: #ccc; }
                """
            )
        else:
            self.setStyleSheet("")
        self.app_state.set("theme", theme, silent=True)

    def open_settings_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Settings")
        form = QFormLayout(dlg)

        theme_combo = QComboBox(dlg)
        theme_combo.addItems(["Light", "Dark"])
        theme_combo.setCurrentText(self.app_state.get("theme", "Light"))

        analytics_check = QCheckBox("Enable anonymous analytics (opt-in, local log only)")
        analytics_check.setChecked(bool(self.app_state.get("analytics_enabled", False)))

        form.addRow("Theme", theme_combo)
        form.addRow("", analytics_check)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        form.addRow(buttons)

        def accept():
            self.apply_theme(theme_combo.currentText())
            self.app_state.set("analytics_enabled", analytics_check.isChecked(), silent=True)
            dlg.accept()

        buttons.accepted.connect(accept)
        buttons.rejected.connect(dlg.reject)
        dlg.exec()

    def run_diagnostics(self) -> None:
        """Internal QA suite: runs all grids through PatternSolver and verifies zero overlaps."""
        if not self.app_state.current_image:
            QMessageBox.information(self, "Diagnostics", "Load an image first to run diagnostics.")
            return
        try:
            grids = ["Square", "Hexagonal", "Polar", "Voronoi", "Moiré", "Adaptive Stipple"]
            img = self.app_state.processed_image or self.app_state.current_image.convert("L")
            results: list[str] = []
            for grid in grids:
                cfg = SolverConfig(
                    physical_width=12.0,
                    physical_height=12.0,
                    horizontal_spacing=0.58,
                    vertical_spacing=0.58,
                    grid_type=grid,
                    min_d=0.1,
                    max_d=0.5,
                    min_gap=0.08,
                    border_distance=0.25,
                    num_rings=10,
                    angular_steps=24,
                    voronoi_seeds=150,
                    lloyd_iterations=2,
                )
                res = self.hole_generator.solve(img, cfg)
                m = res.metrics
                results.append(
                    f"{grid}: {m.hole_count} holes, {m.open_area_percent:.1f}% open, "
                    f"{m.overlap_count} overlaps, {m.solve_time_ms:.1f} ms"
                )
            QMessageBox.information(self, "Diagnostics", "\n".join(results))
        except Exception as exc:
            QMessageBox.warning(self, "Diagnostics", f"Failed: {exc}")

    def _analytics_event(self, name: str) -> None:
        """Local opt-in analytics stub with log sanitization."""
        try:
            if not bool(self.app_state.get("analytics_enabled", False)):
                return
            logging.info("analytics_event:%s", sanitize_log_text(name, max_len=64))
        except Exception:
            pass
