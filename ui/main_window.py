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
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QRectF,
    QSettings,
    QSignalBlocker,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QFont,
    QFontDatabase,
    QIcon,
    QImage,
    QPainter,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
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
    QStackedWidget,
    QStatusBar,
    QTextEdit,
    QToolBar,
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
    # Grid specific (0 = Auto: spaced by the hole pitch)
    "num_rings": 0,
    "angular_steps": 0,
    "polar_center_x": 0.5,
    "polar_center_y": 0.5,
    "voronoi_seeds": 0,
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
    "theme": "Dark",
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

# Width of the label column in the control panel so every field lines up.
_LABEL_WIDTH = 118
# Canvas padding around the pattern sheet; it holds the sheet's drop shadow.
_SHEET_MARGIN = 14
_DROPPABLE_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp", ".gif"}
)
_SOLVER_MODE_HINTS = {
    "Area-Preserving": "Hole area follows the image tone, for the most faithful tones.",
    "Standard": "Hole diameter follows the image tone: punchier, with lighter mid-tones.",
    "Relaxed (Lloyd/Force)": "Seeds gather in dark areas and relax apart before sizing.",
    "Error-Diffused": "Carries rounding error to neighbors like a halftone, so even tones "
    "lighter than the smallest hole come through.",
}

_STYLE_TEMPLATE = """
QToolBar#MainToolBar {
    background: %(bar)s; border: none; border-bottom: 1px solid %(border)s; padding: 5px 8px; spacing: 3px;
}
QToolBar#MainToolBar QToolButton { padding: 5px 10px; border-radius: 6px; color: %(text)s; }
QToolBar#MainToolBar QToolButton:hover { background: %(hover)s; }
QToolBar#MainToolBar QToolButton#PrimaryAction, QPushButton#PrimaryButton {
    background: %(accent)s; color: #ffffff; font-weight: 600; border: none; border-radius: 6px;
}
QToolBar#MainToolBar QToolButton#PrimaryAction:hover, QPushButton#PrimaryButton:hover {
    background: %(accent_hover)s;
}
QPushButton#PrimaryButton { padding: 8px 20px; }
QFrame#SectionCard { background: %(card)s; border: 1px solid %(border)s; border-radius: 8px; }
QToolButton#SectionHeader {
    background: transparent; border: none; border-radius: 0; padding: 7px 0px; color: %(text)s;
}
QToolButton#SectionHeader:hover { color: %(accent_text)s; }
QLabel#PaneTitle { font-size: 10.5pt; font-weight: 600; color: %(text)s; }
QLabel#CardCaption, QLabel#HintLabel { color: %(muted)s; }
QFrame#PreviewCard { background: %(card)s; border: 1px solid %(border)s; border-radius: 8px; }
QLabel#PreviewImage { color: %(muted)s; }
QLabel#CanvasLabel, QFrame#EmptyState { background: %(canvas)s; }
QLabel#EmptyTitle { font-size: 15pt; font-weight: 600; color: %(text)s; }
QLabel#EmptySubtitle { color: %(muted)s; }
QLabel#MetricChip {
    background: %(chip)s; border: 1px solid %(chip_border)s; border-radius: 10px;
    padding: 2px 9px; color: %(chip_text)s;
}
QLabel#MetricChip[warn="true"] { color: %(warn)s; border-color: %(warn)s; }
QStatusBar { color: %(muted)s; }
QStatusBar::item { border: none; }
"""

_LIGHT_COLORS = {
    "text": "#1f2328", "muted": "#5f6368", "card": "#ffffff", "border": "#dfe1e5",
    "canvas": "#d9dce1", "chip": "#eef1f5", "chip_border": "#d5dae1", "chip_text": "#2b2f36",
    "warn": "#c5221f", "bar": "#fbfbfb", "hover": "#e8eaed", "accent": "#0b57d0",
    "accent_hover": "#0a4cb8", "accent_text": "#0b57d0",
}

_DARK_COLORS = {
    "text": "#e8eaed", "muted": "#9aa0a6", "card": "#252629", "border": "#34363a",
    "canvas": "#161718", "chip": "#2b2e33", "chip_border": "#3b3f46", "chip_text": "#dfe3ea",
    "warn": "#f28b82", "bar": "#1f1f20", "hover": "#34373c", "accent": "#3b82f6",
    "accent_hover": "#2f6fe0", "accent_text": "#8ab4f8",
}

_LIGHT_STYLE = _STYLE_TEMPLATE % _LIGHT_COLORS
_DARK_STYLE = _STYLE_TEMPLATE % _DARK_COLORS

# Icon fonts shipped with Windows 11 / 10; without either, toolbar buttons stay text-only.
_ICON_FONTS = ("Segoe Fluent Icons", "Segoe MDL2 Assets")
_GLYPHS = {
    "open": "\ue8e5",
    "save": "\ue74e",
    "load": "\ue838",
    "export": "\uede1",
    "dark": "\ue708",
    "light": "\ue706",
    "photo": "\ueb9f",
}


def _glyph_icon(glyph: str, color: str, family: str, size: int = 16) -> QIcon:
    """Render one icon-font glyph into a crisp (2x) QIcon."""
    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    font = QFont(family)
    font.setPixelSize(int(size * scale * 0.85))
    painter.setFont(font)
    painter.setPen(QColor(color))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, glyph)
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return QIcon(pixmap)

# Hand-rolled widget colors for platforms that ignore Qt's native dark color scheme request.
_DARK_FALLBACK_STYLE = """
QMainWindow, QWidget, QDialog { background: #1e1e1e; color: #e6e6e6; }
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
QMenuBar, QMenu, QToolBar { background: #252525; color: #eee; }
QMenu::item:selected { background: #2d5a88; }
QDockWidget::title { background: #2b2b2b; color: #eee; padding: 4px; }
QStatusBar { background: #252525; color: #ccc; }
"""


class _CollapsibleSection(QFrame):
    """Control-panel card with a clickable header that shows or hides its body."""

    def __init__(self, title: str, *, expanded: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("SectionCard")
        self.header = QToolButton()
        self.header.setObjectName("SectionHeader")
        self.header.setText(title)
        self.header.setAutoRaise(True)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        font = self.header.font()
        font.setBold(True)
        self.header.setFont(font)
        self.header.clicked.connect(lambda: self.set_expanded(self.body.isHidden()))

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(2, 2, 0, 8)
        self.body_layout.setSpacing(6)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 2, 10, 2)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.body)
        self.set_expanded(expanded)

    def set_expanded(self, expanded: bool) -> None:
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.body.setVisible(expanded)


class _WheelGuard(QObject):
    """Let the mouse wheel scroll the panel instead of changing a control the user never clicked."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel and isinstance(obj, QWidget) and not obj.hasFocus():
            event.ignore()
            return True
        return super().eventFilter(obj, event)


class _PreviewLabel(QLabel):
    """Image label that rescales its source pixmap (aspect preserved) whenever it is resized."""

    def __init__(self, placeholder: str = "", parent: QWidget | None = None):
        super().__init__(placeholder, parent)
        self._source: QPixmap | None = None
        self.setObjectName("PreviewImage")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(160, 90)

    def set_source_pixmap(self, pixmap: QPixmap) -> None:
        # Previews never need full camera resolution; a capped copy keeps resizing smooth.
        if max(pixmap.width(), pixmap.height()) > 1600:
            pixmap = pixmap.scaled(
                1600,
                1600,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        self._source = pixmap
        self._rescale()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source is None or self._source.isNull():
            return
        self.setPixmap(
            self._source.scaled(
                self.contentsRect().size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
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
        # Theme is a personal preference remembered across launches (Dark unless changed).
        stored_theme = QSettings("Holio", "Holio").value("theme")
        if stored_theme in ("Light", "Dark"):
            self.app_state.set("theme", stored_theme, silent=True)
        self._icon_family = next((f for f in _ICON_FONTS if f in QFontDatabase.families()), None)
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

        # Re-fit the pattern preview after the canvas is resized (only while in "Fit" mode)
        self._refit_timer = QTimer(self)
        self._refit_timer.setSingleShot(True)
        self._refit_timer.setInterval(40)
        self._refit_timer.timeout.connect(self._refit_if_needed)

        self.app_state.key_changed.connect(self._on_state_key_changed)

        self.init_ui()
        self.create_menu_bar()
        self.create_tool_bar()
        self.create_status_bar()
        self._sync_controls_from_state()

    def init_ui(self) -> None:
        """Initialize the user interface."""
        self.setWindowTitle("Holio - Image to Hole Mapping")
        self._place_on_screen(1400, 900)
        self.setAcceptDrops(True)

        icon_path = os.path.join(_get_app_base_path(), "icon.ico")
        if os.path.isfile(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 6, 8, 4)

        self.main_splitter = QSplitter(Qt.Orientation.Vertical)
        self.main_splitter.setChildrenCollapsible(False)
        main_layout.addWidget(self.main_splitter)

        self.create_top_images_section()
        self.main_splitter.addWidget(self.top_images_widget)

        self.create_final_image_section()
        self.main_splitter.addWidget(self.final_image_widget)

        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([230, 600])

        self.create_control_panel()
        self.apply_theme(self.app_state.get("theme", "Dark"))

    def _place_on_screen(self, width: int, height: int) -> None:
        """Size the window to fit the available screen area and center it."""
        screen = self.screen()
        if screen is None:
            self.setGeometry(100, 100, width, height)
            return
        avail = screen.availableGeometry()
        w = min(width, avail.width() - 40)
        h = min(height, avail.height() - 60)
        self.resize(w, h)
        self.move(avail.center() - QPoint(w // 2, h // 2))

    def create_top_images_section(self) -> None:
        """Create the collapsible top preview section."""
        self.top_images_widget = QWidget()
        main_layout = QVBoxLayout(self.top_images_widget)
        main_layout.setContentsMargins(0, 0, 0, 4)
        main_layout.setSpacing(4)

        header_layout = QHBoxLayout()
        title = QLabel("Preview")
        title.setObjectName("PaneTitle")
        header_layout.addWidget(title)

        self.collapse_button = QToolButton()
        self.collapse_button.setText("▲ Collapse")
        self.collapse_button.setCheckable(True)
        self.collapse_button.setChecked(False)
        self.collapse_button.setAutoRaise(True)
        self.collapse_button.clicked.connect(self.toggle_preview_collapse)
        header_layout.addStretch()
        header_layout.addWidget(self.collapse_button)
        main_layout.addLayout(header_layout)

        self.images_container = QWidget()
        top_layout = QHBoxLayout(self.images_container)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(8)

        self.original_image_label = _PreviewLabel("No image loaded")
        self.processed_image_label = _PreviewLabel("No image loaded")
        original_card, self.original_caption = self._preview_card(
            "Original", self.original_image_label
        )
        processed_card, self.processed_caption = self._preview_card(
            "Processed (what the solver sees)", self.processed_image_label
        )
        top_layout.addWidget(original_card)
        top_layout.addWidget(processed_card)
        main_layout.addWidget(self.images_container, 1)

    @staticmethod
    def _preview_card(caption: str, image_label: QLabel) -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("PreviewCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)
        caption_label = QLabel(caption)
        caption_label.setObjectName("CardCaption")
        caption_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(caption_label)
        layout.addWidget(image_label, 1)
        return card, caption_label

    def create_final_image_section(self) -> None:
        """Create the perforation pattern pane: a fixed zoom bar above a scrollable canvas."""
        self.final_image_widget = QWidget()
        pane_layout = QVBoxLayout(self.final_image_widget)
        pane_layout.setContentsMargins(0, 4, 0, 0)
        pane_layout.setSpacing(4)

        header_layout = QHBoxLayout()
        header_layout.setSpacing(6)
        title = QLabel("Perforation Pattern")
        title.setObjectName("PaneTitle")
        header_layout.addWidget(title)
        header_layout.addSpacing(6)

        self.metric_chips: dict[str, QLabel] = {}
        for key, tip in (
            ("holes", "Number of holes"),
            ("open", "Open area: share of the panel that is cut away"),
            ("gap", "Smallest solid web between two holes"),
            ("overlaps", "Holes closer than the minimum gap (should be 0)"),
            ("cut", "Total cutting path length"),
        ):
            chip = QLabel()
            chip.setObjectName("MetricChip")
            chip.setToolTip(tip)
            chip.setVisible(False)
            self.metric_chips[key] = chip
            header_layout.addWidget(chip)
        header_layout.addStretch()

        self.zoom_out_button = QToolButton()
        self.zoom_out_button.setText("−")
        self.zoom_out_button.setToolTip("Zoom out (mouse wheel over the pattern also zooms)")
        self.zoom_out_button.setFixedWidth(30)
        self.zoom_out_button.clicked.connect(self.zoom_out)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setMinimumWidth(48)

        self.zoom_in_button = QToolButton()
        self.zoom_in_button.setText("+")
        self.zoom_in_button.setToolTip("Zoom in")
        self.zoom_in_button.setFixedWidth(30)
        self.zoom_in_button.clicked.connect(self.zoom_in)

        self.fit_button = QToolButton()
        self.fit_button.setText("Fit")
        self.fit_button.setToolTip("Fit the whole panel in view (kept while resizing)")
        self.fit_button.clicked.connect(self.fit_to_window)

        self.fullscreen_button = QToolButton()
        self.fullscreen_button.setText("Full Screen")
        self.fullscreen_button.setToolTip("Show the pattern full screen (Esc to close)")
        self.fullscreen_button.clicked.connect(self.open_fullscreen_view)

        for widget in (
            self.zoom_out_button,
            self.zoom_label,
            self.zoom_in_button,
            self.fit_button,
            self.fullscreen_button,
        ):
            header_layout.addWidget(widget)
        pane_layout.addLayout(header_layout)

        self.final_image_scroll = QScrollArea()
        self.final_image_scroll.setWidgetResizable(True)
        self.final_image_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.final_image_scroll.setFrameShape(QFrame.Shape.NoFrame)

        self.final_image_label = QLabel()
        self.final_image_label.setObjectName("CanvasLabel")
        self.final_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.final_image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.final_image_label.setMinimumSize(400, 300)
        self.final_image_label.setMouseTracking(True)
        self.final_image_label.wheelEvent = self.final_image_wheel_event
        self.final_image_scroll.setWidget(self.final_image_label)

        # Empty-state page shown instead of the canvas until there is a pattern to show
        self.empty_state = QFrame()
        self.empty_state.setObjectName("EmptyState")
        empty_layout = QVBoxLayout(self.empty_state)
        empty_layout.setSpacing(10)
        empty_layout.addStretch()
        self.empty_icon = QLabel()
        self.empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_title = QLabel()
        self.empty_title.setObjectName("EmptyTitle")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_subtitle = QLabel()
        self.empty_subtitle.setObjectName("EmptySubtitle")
        self.empty_subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_subtitle.setWordWrap(True)
        self.empty_open_button = QPushButton("Open Image...")
        self.empty_open_button.setObjectName("PrimaryButton")
        self.empty_open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.empty_open_button.clicked.connect(self.open_image)
        for widget in (self.empty_icon, self.empty_title, self.empty_subtitle):
            empty_layout.addWidget(widget)
        empty_layout.addSpacing(6)
        empty_layout.addWidget(self.empty_open_button, 0, Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addStretch()

        self.canvas_stack = QStackedWidget()
        self.canvas_stack.addWidget(self.empty_state)
        self.canvas_stack.addWidget(self.final_image_scroll)
        pane_layout.addWidget(self.canvas_stack, 1)
        self._show_canvas_message(
            "Start with an image",
            "Drop a photo onto this window, or open one from your computer.",
            show_open_button=True,
        )

        self.zoom_level = 1.0
        self.original_pixmap: QPixmap | None = None
        self._fit_mode = True
        self._canvas_viewport = self.final_image_scroll.viewport()
        self._canvas_viewport.installEventFilter(self)

    def _show_canvas_message(self, title: str, subtitle: str, *, show_open_button: bool) -> None:
        """Replace the canvas with the empty-state page (no image yet, or no holes)."""
        self.empty_title.setText(title)
        self.empty_subtitle.setText(subtitle)
        self.empty_open_button.setVisible(show_open_button)
        self.canvas_stack.setCurrentWidget(self.empty_state)
        for chip in self.metric_chips.values():
            chip.setVisible(False)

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
            # Cap the zoomed pixmap's long edge so deep zoom cannot allocate gigabytes.
            long_edge = max(self.original_pixmap.width(), self.original_pixmap.height(), 1)
            self._zoom_to(min(10.0, 12000.0 / long_edge, self.zoom_level * 1.2))

    def zoom_out(self) -> None:
        """Zoom out on the final image."""
        if self.original_pixmap:
            self._zoom_to(max(0.05, self.zoom_level / 1.2))

    def _zoom_to(self, level: float) -> None:
        """Apply a manual zoom level while keeping the same spot centered in the canvas."""
        self._fit_mode = False
        bars = (
            self.final_image_scroll.horizontalScrollBar(),
            self.final_image_scroll.verticalScrollBar(),
        )
        centers = [
            (bar.value() + bar.pageStep() / 2) / max(1, bar.maximum() + bar.pageStep())
            for bar in bars
        ]
        self.zoom_level = level
        self.update_zoom_display()

        def restore_center() -> None:
            for bar, center in zip(bars, centers):
                span = bar.maximum() + bar.pageStep()
                bar.setValue(int(round(center * span - bar.pageStep() / 2)))

        # Scroll ranges update on the next layout pass, so restore the center afterwards.
        QTimer.singleShot(0, restore_center)

    def fit_to_window(self) -> None:
        """Fit the final preview image to the canvas and keep it fitted while resizing."""
        self._fit_mode = True
        if not self.original_pixmap or self.original_pixmap.isNull():
            return
        available_size = self.final_image_scroll.viewport().size()
        image_size = self.original_pixmap.size()
        if image_size.width() <= 0 or image_size.height() <= 0:
            return

        avail_w = max(50, available_size.width() - 2 * _SHEET_MARGIN - 8)
        avail_h = max(50, available_size.height() - 2 * _SHEET_MARGIN - 8)
        scale_x = avail_w / image_size.width()
        scale_y = avail_h / image_size.height()
        self.zoom_level = max(0.05, min(scale_x, scale_y))
        self.update_zoom_display()

    def _refit_if_needed(self) -> None:
        if self._fit_mode and self.original_pixmap is not None:
            self.fit_to_window()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self._canvas_viewport and event.type() == QEvent.Type.Resize and self._fit_mode:
            self._refit_timer.start()
        return super().eventFilter(obj, event)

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
        viewport = self.final_image_scroll.viewport().size()
        fits = (
            scaled_pixmap.width() + 2 * _SHEET_MARGIN <= viewport.width()
            and scaled_pixmap.height() + 2 * _SHEET_MARGIN <= viewport.height()
        )
        self.final_image_label.setPixmap(self._sheet_pixmap(scaled_pixmap) if fits else scaled_pixmap)
        self.canvas_stack.setCurrentWidget(self.final_image_scroll)

    @staticmethod
    def _sheet_pixmap(pixmap: QPixmap) -> QPixmap:
        """Lay the pattern on a soft drop shadow so the panel reads as a sheet on the canvas."""
        m = _SHEET_MARGIN
        framed = QPixmap(pixmap.width() + 2 * m, pixmap.height() + 2 * m)
        framed.fill(Qt.GlobalColor.transparent)
        painter = QPainter(framed)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        for step in range(m, 0, -2):
            painter.setBrush(QColor(0, 0, 0, max(4, 26 - 2 * step)))
            painter.drawRoundedRect(
                QRectF(m - step, m - step + 3, pixmap.width() + 2 * step, pixmap.height() + 2 * step),
                step,
                step,
            )
        painter.drawPixmap(m, m, pixmap)
        painter.end()
        return framed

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

    def _add_row(
        self, layout: QVBoxLayout, text: str, field: QWidget | QLayout, *, indent: int = 0
    ) -> tuple[QWidget, QLabel]:
        """Add a 'label | field' row whose field column lines up across the control panel."""
        row = QWidget()
        row.setMinimumHeight(self._row_height)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(indent, 0, 0, 0)
        row_layout.setSpacing(6)
        label = QLabel(text)
        label.setFixedWidth(_LABEL_WIDTH - indent)
        row_layout.addWidget(label)
        if isinstance(field, QLayout):
            row_layout.addLayout(field, 1)
        else:
            row_layout.addWidget(field, 1)
        layout.addWidget(row)
        return row, label

    def _slider_field(self, slider: QSlider, fmt: Callable[[int], str]) -> QHBoxLayout:
        """Pair a slider with a live value readout."""
        readout = QLabel()
        readout.setFixedWidth(40)
        readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        def refresh() -> None:
            readout.setText(fmt(slider.value()))

        slider.valueChanged.connect(refresh)
        self._slider_readouts.append(refresh)
        refresh()

        box = QHBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(6)
        box.addWidget(slider, 1)
        box.addWidget(readout)
        return box

    @staticmethod
    def _distance_spin(maximum: float, step: float, tooltip: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.0, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(4)
        spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        spin.setSuffix('"')
        spin.setToolTip(tooltip)
        return spin

    def create_control_panel(self) -> None:
        """Create the dockable control panel."""
        self.control_dock = QDockWidget("Controls", self)
        self.control_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self._slider_readouts: list[Callable[[], None]] = []
        # Every row is at least as tall as a spin box so slider rows keep the same rhythm.
        self._row_height = QDoubleSpinBox().sizeHint().height()

        control_container = QWidget()
        control_layout = QVBoxLayout(control_container)
        control_layout.setContentsMargins(8, 8, 8, 10)
        control_layout.setSpacing(8)

        def int_spin(minimum: int, maximum: int) -> QSpinBox:
            spin = QSpinBox()
            spin.setRange(minimum, maximum)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            return spin

        def float_spin(
            minimum: float, maximum: float, decimals: int, step: float, suffix: str = ""
        ) -> QDoubleSpinBox:
            spin = QDoubleSpinBox()
            spin.setRange(minimum, maximum)
            spin.setDecimals(decimals)
            spin.setSingleStep(step)
            spin.setSuffix(suffix)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            return spin

        def rows_container() -> tuple[QWidget, QVBoxLayout]:
            container = QWidget()
            container_layout = QVBoxLayout(container)
            container_layout.setContentsMargins(0, 0, 0, 0)
            container_layout.setSpacing(6)
            return container, container_layout

        # ---- Panel Size ----
        panel_section = _CollapsibleSection("Panel Size")
        panel_layout = panel_section.body_layout

        self.units_combo = QComboBox()
        self.units_combo.addItems(["Inches", "mm"])
        self.units_combo.currentTextChanged.connect(self.on_units_changed)
        self._add_row(panel_layout, "Units:", self.units_combo)

        self.width_spin = self._distance_spin(
            10000.0 * 25.4, 0.5, "Panel width. Units follow selection (Inches/mm)."
        )
        self.width_spin.setMinimum(0.01)
        self.width_spin.valueChanged.connect(
            lambda v: self._on_panel_dimension_changed("panel_width", v)
        )
        self._add_row(panel_layout, "Width:", self.width_spin)

        self.height_spin = self._distance_spin(
            10000.0 * 25.4, 0.5, "Panel height. Units follow selection (Inches/mm)."
        )
        self.height_spin.setMinimum(0.01)
        self.height_spin.valueChanged.connect(
            lambda v: self._on_panel_dimension_changed("panel_height", v)
        )
        self._add_row(panel_layout, "Height:", self.height_spin)

        self.aspect_lock_check = QCheckBox("Lock aspect ratio")
        self.aspect_lock_check.setToolTip(
            "Keep width and height proportional when you edit either one,\n"
            "so the image is not stretched on the panel."
        )
        self.aspect_lock_check.toggled.connect(self.toggle_aspect_lock)
        self._add_row(panel_layout, "", self.aspect_lock_check)

        self.border_spin = self._distance_spin(
            500.0 * 25.4, 0.05, "Minimum solid border clearance around panel edges."
        )
        self.border_spin.valueChanged.connect(lambda v: self._set_distance("border_distance", v))
        self._add_row(panel_layout, "Border:", self.border_spin)

        control_layout.addWidget(panel_section)

        # ---- Image Adjustments ----
        adjustments_section = _CollapsibleSection("Image Adjustments")
        adjustments_layout = adjustments_section.body_layout

        def percent(v: int) -> str:
            return f"{v}%"

        self.brightness_slider = QSlider(Qt.Orientation.Horizontal)
        self.brightness_slider.setRange(10, 300)
        self.brightness_slider.valueChanged.connect(self.update_brightness)
        self._add_row(
            adjustments_layout, "Brightness:", self._slider_field(self.brightness_slider, percent)
        )

        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(10, 300)
        self.contrast_slider.valueChanged.connect(self.update_contrast)
        self._add_row(
            adjustments_layout, "Contrast:", self._slider_field(self.contrast_slider, percent)
        )

        self.sharpness_slider = QSlider(Qt.Orientation.Horizontal)
        self.sharpness_slider.setRange(10, 300)
        self.sharpness_slider.valueChanged.connect(self.update_sharpness)
        self._add_row(
            adjustments_layout, "Sharpness:", self._slider_field(self.sharpness_slider, percent)
        )

        self.saturation_slider = QSlider(Qt.Orientation.Horizontal)
        self.saturation_slider.setRange(0, 300)
        self.saturation_slider.setToolTip("Color saturation before the image is converted to gray.")
        self.saturation_slider.valueChanged.connect(self.update_saturation)
        self._add_row(
            adjustments_layout, "Saturation:", self._slider_field(self.saturation_slider, percent)
        )

        self.blur_spin = float_spin(0.0, 20.0, 2, 0.1, " px")
        self.blur_spin.valueChanged.connect(lambda v: self.app_state.set("blur_radius", v))
        self._add_row(adjustments_layout, "Blur Radius:", self.blur_spin)

        self.gamma_spin = float_spin(0.10, 4.0, 2, 0.05)
        self.gamma_spin.setToolTip("Below 1 brightens mid-tones, above 1 darkens them.")
        self.gamma_spin.valueChanged.connect(lambda v: self.app_state.set("gamma", v))
        self._add_row(adjustments_layout, "Gamma:", self.gamma_spin)

        control_layout.addWidget(adjustments_section)

        # ---- Filters ----
        self.filters_section = _CollapsibleSection("Filters", expanded=False)
        filters_layout = self.filters_section.body_layout
        sub_indent = 22

        def params_container() -> tuple[QWidget, QVBoxLayout]:
            container, container_layout = rows_container()
            container.setVisible(False)
            return container, container_layout

        self.equalize_check = QCheckBox("Histogram Equalization")
        self.equalize_check.stateChanged.connect(
            lambda: self.app_state.set("apply_equalize", self.equalize_check.isChecked())
        )
        filters_layout.addWidget(self.equalize_check)

        # Edge Detection
        self.edge_detection_check = QCheckBox("Edge Detection")
        self.edge_detection_check.stateChanged.connect(self.toggle_edge_detection)
        filters_layout.addWidget(self.edge_detection_check)

        self.edge_params_widget, edge_params_layout = params_container()
        self.edge_type_combo = QComboBox()
        self.edge_type_combo.addItems(["Sobel", "Laplacian", "Canny"])
        self.edge_type_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("edge_detection_type", t)
        )
        self._add_row(edge_params_layout, "Method", self.edge_type_combo, indent=sub_indent)

        self.edge_strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.edge_strength_slider.setRange(0, 100)
        self.edge_strength_slider.valueChanged.connect(
            lambda v: self.app_state.set("edge_detection_strength", v / 100.0)
        )
        self._add_row(
            edge_params_layout,
            "Strength",
            self._slider_field(self.edge_strength_slider, percent),
            indent=sub_indent,
        )
        filters_layout.addWidget(self.edge_params_widget)

        # Unsharp Mask (container ensures labels + spinboxes toggle together)
        self.unsharp_check = QCheckBox("Unsharp Mask")
        self.unsharp_check.stateChanged.connect(self.toggle_unsharp)
        filters_layout.addWidget(self.unsharp_check)

        self.unsharp_params_widget, unsharp_params_layout = params_container()
        self.unsharp_radius_spin = float_spin(0.1, 10.0, 2, 0.1, " px")
        self.unsharp_radius_spin.valueChanged.connect(
            lambda v: self.app_state.set("unsharp_radius", v)
        )
        self._add_row(unsharp_params_layout, "Radius", self.unsharp_radius_spin, indent=sub_indent)

        self.unsharp_percent_spin = int_spin(0, 500)
        self.unsharp_percent_spin.setSuffix("%")
        self.unsharp_percent_spin.valueChanged.connect(
            lambda v: self.app_state.set("unsharp_percent", v)
        )
        self._add_row(unsharp_params_layout, "Amount", self.unsharp_percent_spin, indent=sub_indent)

        self.unsharp_threshold_spin = int_spin(0, 255)
        self.unsharp_threshold_spin.setToolTip("Minimum brightness change that gets sharpened.")
        self.unsharp_threshold_spin.valueChanged.connect(
            lambda v: self.app_state.set("unsharp_threshold", v)
        )
        self._add_row(
            unsharp_params_layout, "Min. change", self.unsharp_threshold_spin, indent=sub_indent
        )
        filters_layout.addWidget(self.unsharp_params_widget)

        # Emboss
        self.emboss_check = QCheckBox("Emboss")
        self.emboss_check.stateChanged.connect(self.toggle_emboss)
        filters_layout.addWidget(self.emboss_check)

        self.emboss_params_widget, emboss_params_layout = params_container()
        self.emboss_strength_spin = float_spin(0.0, 1.0, 2, 0.05)
        self.emboss_strength_spin.valueChanged.connect(
            lambda v: self.app_state.set("emboss_strength", v)
        )
        self._add_row(emboss_params_layout, "Strength", self.emboss_strength_spin, indent=sub_indent)

        self.emboss_dir_combo = QComboBox()
        self.emboss_dir_combo.addItems(
            ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]
        )
        self.emboss_dir_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("emboss_direction", t)
        )
        self._add_row(emboss_params_layout, "Direction", self.emboss_dir_combo, indent=sub_indent)
        filters_layout.addWidget(self.emboss_params_widget)

        # Noise Reduction
        self.noise_check = QCheckBox("Noise Reduction")
        self.noise_check.stateChanged.connect(self.toggle_noise_reduction)
        filters_layout.addWidget(self.noise_check)

        self.noise_params_widget, noise_params_layout = params_container()
        self.noise_type_combo = QComboBox()
        self.noise_type_combo.addItems(["Median", "Bilateral"])
        self.noise_type_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("noise_reduction_type", t)
        )
        self._add_row(noise_params_layout, "Method", self.noise_type_combo, indent=sub_indent)

        self.noise_strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.noise_strength_slider.setRange(0, 100)
        self.noise_strength_slider.valueChanged.connect(
            lambda v: self.app_state.set("noise_reduction_strength", v / 100.0)
        )
        self._add_row(
            noise_params_layout,
            "Strength",
            self._slider_field(self.noise_strength_slider, percent),
            indent=sub_indent,
        )
        filters_layout.addWidget(self.noise_params_widget)

        control_layout.addWidget(self.filters_section)

        # ---- Holes ----
        holes_section = _CollapsibleSection("Holes")
        hole_layout = holes_section.body_layout

        self.grid_combo = QComboBox()
        self.grid_combo.addItems(
            ["Square", "Hexagonal", "Polar", "Voronoi", "Moiré", "Adaptive Stipple"]
        )
        self.grid_combo.currentTextChanged.connect(self.on_grid_type_changed)
        self._add_row(hole_layout, "Grid Type:", self.grid_combo)

        self.min_d_spin = self._distance_spin(
            100.0 * 25.4, 0.01, "Minimum hole diameter. Smaller values produce finer details."
        )
        self.min_d_spin.setMinimum(0.001)
        self.min_d_spin.valueChanged.connect(lambda v: self._set_distance("min_d", v))
        self._add_row(hole_layout, "Min Diameter:", self.min_d_spin)

        self.max_d_spin = self._distance_spin(
            100.0 * 25.4, 0.01, "Maximum hole diameter. Larger values increase open area."
        )
        self.max_d_spin.setMinimum(0.001)
        self.max_d_spin.valueChanged.connect(lambda v: self._set_distance("max_d", v))
        self._add_row(hole_layout, "Max Diameter:", self.max_d_spin)

        self.min_gap_spin = self._distance_spin(
            100.0 * 25.4, 0.01, "Minimum solid web thickness between adjacent holes."
        )
        self.min_gap_spin.valueChanged.connect(lambda v: self._set_distance("min_gap", v))
        self._add_row(hole_layout, "Min Gap:", self.min_gap_spin)

        # Shape controls
        self.shape_combo = QComboBox()
        self.shape_combo.addItems(["Circle", "Polygon", "Custom"])
        self.shape_combo.currentTextChanged.connect(self._on_shape_changed)
        self.shape_row, self.shape_label = self._add_row(hole_layout, "Shape:", self.shape_combo)

        self.sides_spin = int_spin(3, DEFAULT_LIMITS.max_polygon_sides)
        self.sides_spin.valueChanged.connect(lambda v: self.app_state.set("num_sides", v))
        self.sides_container, self.sides_label = self._add_row(
            hole_layout, "Sides:", self.sides_spin
        )

        custom_shape_field = QHBoxLayout()
        custom_shape_field.setContentsMargins(0, 0, 0, 0)
        self.custom_shape_label = QLabel("None")
        self.import_svg_shape_btn = QPushButton("Import SVG...")
        self.import_svg_shape_btn.clicked.connect(self.import_custom_svg_shape)
        custom_shape_field.addWidget(self.custom_shape_label, 1)
        custom_shape_field.addWidget(self.import_svg_shape_btn)
        self.custom_shape_widget, _ = self._add_row(hole_layout, "Custom Shape:", custom_shape_field)

        self.rotation_spin = float_spin(-180.0, 180.0, 2, 1.0, "°")
        self.rotation_spin.valueChanged.connect(lambda v: self.app_state.set("rotation_angle", v))
        self.rotation_row, self.rotation_label = self._add_row(
            hole_layout, "Shape Rotation:", self.rotation_spin
        )

        self.grid_rotation_spin = float_spin(-180.0, 180.0, 2, 1.0, "°")
        self.grid_rotation_spin.valueChanged.connect(
            lambda v: self.app_state.set("grid_rotation_degrees", v)
        )
        self.grid_rot_row, self.grid_rot_label = self._add_row(
            hole_layout, "Grid Angle:", self.grid_rotation_spin
        )

        # Polar controls container
        self.polar_widget, self.polar_layout = rows_container()
        self.polar_rings_spin = int_spin(0, 1000)
        self.polar_rings_spin.setSpecialValueText("Auto")
        self.polar_rings_spin.setToolTip(
            "Number of rings. Auto spaces rings one hole pitch apart, like the other grids."
        )
        self.polar_rings_spin.valueChanged.connect(lambda v: self.app_state.set("num_rings", v))
        self._add_row(self.polar_layout, "Rings:", self.polar_rings_spin)

        self.polar_rays_spin = int_spin(0, 1000)
        self.polar_rays_spin.setSpecialValueText("Auto")
        self.polar_rays_spin.setToolTip(
            "Maximum holes per ring (gives a spoked look). Auto fills every ring at the hole pitch."
        )
        self.polar_rays_spin.valueChanged.connect(
            lambda v: self.app_state.set("angular_steps", v)
        )
        self._add_row(self.polar_layout, "Rays:", self.polar_rays_spin)

        self.polar_center_x_spin = float_spin(0.0, 1.0, 4, 0.01)
        self.polar_center_x_spin.setToolTip("Horizontal center as a fraction of panel width.")
        self.polar_center_x_spin.valueChanged.connect(
            lambda v: self.app_state.set("polar_center_x", v)
        )
        self._add_row(self.polar_layout, "Center X:", self.polar_center_x_spin)

        self.polar_center_y_spin = float_spin(0.0, 1.0, 4, 0.01)
        self.polar_center_y_spin.setToolTip("Vertical center as a fraction of panel height.")
        self.polar_center_y_spin.valueChanged.connect(
            lambda v: self.app_state.set("polar_center_y", v)
        )
        self._add_row(self.polar_layout, "Center Y:", self.polar_center_y_spin)
        hole_layout.addWidget(self.polar_widget)

        # Voronoi / Stipple controls
        self.voronoi_widget, self.voronoi_layout = rows_container()
        self.voronoi_seeds_spin = int_spin(0, DEFAULT_LIMITS.max_voronoi_seeds)
        self.voronoi_seeds_spin.setSpecialValueText("Auto")
        self.voronoi_seeds_spin.setToolTip(
            "Number of cells / dots. Auto matches the hole pitch so the picture has the same\n"
            "density as the regular grids."
        )
        self.voronoi_seeds_spin.valueChanged.connect(
            lambda v: self.app_state.set("voronoi_seeds", v)
        )
        self._add_row(self.voronoi_layout, "Seed Count:", self.voronoi_seeds_spin)

        self.voronoi_scale_widget, voro_scale_layout = rows_container()
        self.voronoi_min_scale_spin = float_spin(0.05, 1.0, 3, 0.01)
        self.voronoi_min_scale_spin.valueChanged.connect(self.on_voronoi_min_scale_changed)
        self._add_row(voro_scale_layout, "Min Scale:", self.voronoi_min_scale_spin)

        self.voronoi_max_scale_spin = float_spin(0.05, 1.0, 3, 0.01)
        self.voronoi_max_scale_spin.valueChanged.connect(self.on_voronoi_max_scale_changed)
        self._add_row(voro_scale_layout, "Max Scale:", self.voronoi_max_scale_spin)
        self.voronoi_layout.addWidget(self.voronoi_scale_widget)
        hole_layout.addWidget(self.voronoi_widget)

        # Moiré controls
        self.moire_widget, self.moire_layout = rows_container()
        self.moire_freq1_spin = int_spin(1, 1000)
        self.moire_freq1_spin.valueChanged.connect(
            lambda v: self.app_state.set("moire_frequency1", v)
        )
        self._add_row(self.moire_layout, "Frequency 1:", self.moire_freq1_spin)

        self.moire_freq2_spin = int_spin(1, 1000)
        self.moire_freq2_spin.valueChanged.connect(
            lambda v: self.app_state.set("moire_frequency2", v)
        )
        self._add_row(self.moire_layout, "Frequency 2:", self.moire_freq2_spin)

        self.moire_angle1_spin = float_spin(-180.0, 180.0, 2, 0.5, "°")
        self.moire_angle1_spin.valueChanged.connect(
            lambda v: self.app_state.set("moire_angle1", v)
        )
        self._add_row(self.moire_layout, "Angle 1:", self.moire_angle1_spin)

        self.moire_angle2_spin = float_spin(-180.0, 180.0, 2, 0.5, "°")
        self.moire_angle2_spin.valueChanged.connect(
            lambda v: self.app_state.set("moire_angle2", v)
        )
        self._add_row(self.moire_layout, "Angle 2:", self.moire_angle2_spin)

        self.moire_blend_combo = QComboBox()
        self.moire_blend_combo.addItems(["Multiply", "Add", "Minimum", "Maximum"])
        self.moire_blend_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("moire_blend_mode", t)
        )
        self._add_row(self.moire_layout, "Blend:", self.moire_blend_combo)
        hole_layout.addWidget(self.moire_widget)

        self.include_partial_check = QCheckBox("Include partial edge holes")
        self.include_partial_check.stateChanged.connect(
            lambda: self.app_state.set("include_partial", self.include_partial_check.isChecked())
        )
        self._add_row(hole_layout, "", self.include_partial_check)

        control_layout.addWidget(holes_section)

        # ---- Tone Mapping ----
        tone_section = _CollapsibleSection("Tone Mapping")
        tone_layout = tone_section.body_layout

        self.larger_for_combo = QComboBox()
        self.larger_for_combo.addItems(["Darker areas", "Lighter areas"])
        self.larger_for_combo.setToolTip("Which parts of the image get the biggest holes.")
        self.larger_for_combo.currentTextChanged.connect(self._on_larger_for_changed)
        self._add_row(tone_layout, "Larger Holes:", self.larger_for_combo)

        self.mapping_combo = QComboBox()
        self.mapping_combo.addItems(
            ["Linear", "Quadratic", "Cubic", "Square Root", "Exponential", "Logarithmic", "Power Law"]
        )
        self.mapping_combo.setToolTip("Transfer curve mapping image luminance to hole size.")
        self.mapping_combo.currentTextChanged.connect(self._on_mapping_changed)
        self._add_row(tone_layout, "Mapping:", self.mapping_combo)

        self.power_spin = float_spin(0.1, 10.0, 3, 0.1)
        self.power_spin.valueChanged.connect(lambda v: self.app_state.set("power_exponent", v))
        self.power_row_widget, self.power_label = self._add_row(
            tone_layout, "Power Exponent:", self.power_spin
        )

        self.dark_clip_spin = float_spin(0.0, 49.0, 1, 1.0, "%")
        self.dark_clip_spin.setToolTip(
            "Treat the darkest N% of the image as pure black, stretching the remaining tones."
        )
        self.dark_clip_spin.valueChanged.connect(lambda v: self.app_state.set("dark_percent", v))
        self._add_row(tone_layout, "Dark Clip:", self.dark_clip_spin)

        self.light_clip_spin = float_spin(0.0, 49.0, 1, 1.0, "%")
        self.light_clip_spin.setToolTip(
            "Treat the lightest N% of the image as pure white, stretching the remaining tones."
        )
        self.light_clip_spin.valueChanged.connect(lambda v: self.app_state.set("light_percent", v))
        self._add_row(tone_layout, "Light Clip:", self.light_clip_spin)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(0, 255)
        self.threshold_slider.setPageStep(16)
        self.threshold_slider.setToolTip(
            "Leaves the faintest areas of the image solid (no holes).\n"
            "With larger holes for darker areas this clears the light background;\n"
            "with larger holes for lighter areas it clears the dark areas instead.\n"
            "0 = off."
        )
        self.threshold_slider.valueChanged.connect(self._on_threshold_changed)
        self._add_row(
            tone_layout,
            "Threshold:",
            self._slider_field(self.threshold_slider, lambda v: "Off" if v == 0 else str(v)),
        )
        self.threshold_hint = QLabel()
        self.threshold_hint.setObjectName("HintLabel")
        self.threshold_hint.setWordWrap(True)
        self._add_row(tone_layout, "", self.threshold_hint)

        self.fill_slider = QSlider(Qt.Orientation.Horizontal)
        self.fill_slider.setRange(0, 100)
        self.fill_slider.setToolTip(
            "Keep holes only in this share of the image, starting from the areas\n"
            "that get the biggest holes (100% = everywhere, 0% = none)."
        )
        self.fill_slider.valueChanged.connect(self.update_fill_percent)
        self._add_row(tone_layout, "Fill:", self._slider_field(self.fill_slider, percent))

        control_layout.addWidget(tone_section)

        # ---- Pattern Solver Engine ----
        solver_section = _CollapsibleSection("Pattern Solver Engine")
        solver_layout = solver_section.body_layout

        self.solver_mode_combo = QComboBox()
        self.solver_mode_combo.addItems(
            ["Area-Preserving", "Standard", "Relaxed (Lloyd/Force)", "Error-Diffused"]
        )
        self.solver_mode_combo.setToolTip(
            "Area-Preserving: linear open area (d^2).\n"
            "Error-Diffused: Floyd-Steinberg / hex halftone diffusion.\n"
            "Relaxed: Lloyd CVT & repulsive force packing."
        )
        self.solver_mode_combo.currentTextChanged.connect(self._on_solver_mode_changed)
        self._add_row(solver_layout, "Solver Mode:", self.solver_mode_combo)
        self.solver_mode_hint = QLabel()
        self.solver_mode_hint.setObjectName("HintLabel")
        self.solver_mode_hint.setWordWrap(True)
        self._add_row(solver_layout, "", self.solver_mode_hint)

        self.sampling_mode_combo = QComboBox()
        self.sampling_mode_combo.addItems(["Area Average", "Bilinear", "Point"])
        self.sampling_mode_combo.setToolTip("Area Average eliminates high-frequency spatial aliasing.")
        self.sampling_mode_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("sampling_mode", t)
        )
        self._add_row(solver_layout, "Sampling:", self.sampling_mode_combo)

        self.gap_strategy_combo = QComboBox()
        self.gap_strategy_combo.addItems(["Shrink", "Relax", "Prune"])
        self.gap_strategy_combo.setToolTip("How holes that would violate the minimum gap are fixed.")
        self.gap_strategy_combo.currentTextChanged.connect(
            lambda t: self.app_state.set("gap_resolution_strategy", t)
        )
        self._add_row(solver_layout, "Conflict Strategy:", self.gap_strategy_combo)

        self.lloyd_iters_spin = int_spin(0, 25)
        self.lloyd_iters_spin.setToolTip("CVT relaxation passes for Voronoi and Adaptive Stipple.")
        self.lloyd_iters_spin.valueChanged.connect(
            lambda v: self.app_state.set("lloyd_iterations", v)
        )
        self._add_row(solver_layout, "Lloyd Iterations:", self.lloyd_iters_spin)

        self.random_seed_spin = int_spin(0, 9999999)
        self.random_seed_spin.valueChanged.connect(lambda v: self.app_state.set("random_seed", v))
        self._add_row(solver_layout, "Random Seed:", self.random_seed_spin)

        self.discrete_dies_edit = QLineEdit()
        self.discrete_dies_edit.setPlaceholderText("e.g. 0.125, 0.25, 0.5")
        self.discrete_dies_edit.setToolTip(
            "Optional comma-separated CNC punch diameters (in active Units). Leave blank for continuous."
        )
        self.discrete_dies_edit.editingFinished.connect(self._on_discrete_dies_edited)
        self._add_row(solver_layout, "Discrete Dies:", self.discrete_dies_edit)

        self.area_prop_check = QCheckBox("Area-proportional sizing (A ∝ d²)")
        self.area_prop_check.setToolTip(
            "Adjustable in Relaxed mode. Standard always sizes holes by diameter;\n"
            "Area-Preserving and Error-Diffused always size them by area."
        )
        self.area_prop_check.stateChanged.connect(
            lambda: self.app_state.set("area_proportional", self.area_prop_check.isChecked())
        )
        self._add_row(solver_layout, "", self.area_prop_check)

        self.enforce_gap_check = QCheckBox("Enforce min gap (KD-tree)")
        self.enforce_gap_check.stateChanged.connect(
            lambda: self.app_state.set("enforce_min_gap", self.enforce_gap_check.isChecked())
        )
        self._add_row(solver_layout, "", self.enforce_gap_check)

        self.center_grid_check = QCheckBox("Center grid on panel")
        self.center_grid_check.stateChanged.connect(
            lambda: self.app_state.set("center_grid", self.center_grid_check.isChecked())
        )
        self._add_row(solver_layout, "", self.center_grid_check)

        control_layout.addWidget(solver_section)
        control_layout.addStretch()

        # Wheel scrolls the panel unless a control was clicked first; typed values apply on Enter.
        self._wheel_guard = _WheelGuard(self)
        for widget in control_container.findChildren(QWidget):
            if isinstance(widget, (QAbstractSpinBox, QComboBox, QSlider)):
                widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                widget.installEventFilter(self._wheel_guard)
            if isinstance(widget, QAbstractSpinBox):
                widget.setKeyboardTracking(False)

        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setFrameShape(QFrame.Shape.NoFrame)
        control_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        control_scroll.setWidget(control_container)
        self.control_dock.setWidget(control_scroll)
        self.control_dock.setMinimumWidth(330)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.control_dock)
        self.resizeDocks([self.control_dock], [370], Qt.Orientation.Horizontal)

    def _on_mapping_changed(self, mapping_type: str) -> None:
        self.app_state.set("mapping_type", mapping_type)
        self.power_row_widget.setVisible(mapping_type == "Power Law")

    def _on_larger_for_changed(self, larger_for: str) -> None:
        self.app_state.set("larger_for", larger_for)
        self._update_threshold_hint()

    def _on_threshold_changed(self, value: int) -> None:
        self.app_state.set("threshold_grayscale", value)
        self._update_threshold_hint()

    def _update_threshold_hint(self) -> None:
        """Describe in plain words which areas the threshold currently leaves without holes."""
        value = self.threshold_slider.value()
        lighter = self.larger_for_combo.currentText() == "Lighter areas"
        if value <= 0:
            side = "darkest" if lighter else "lightest"
            text = f"Off. Raise it to leave the {side} areas solid."
        elif lighter:
            text = f"No holes where darker than {value}/255"
        else:
            text = f"No holes where lighter than {255 - value}/255"
        self.threshold_hint.setText(text)

    def _on_panel_dimension_changed(self, key: str, display_value: float) -> None:
        """Store a panel width/height edit, scaling the other side when the aspect is locked."""
        other_key, other_spin = (
            ("panel_height", self.height_spin)
            if key == "panel_width"
            else ("panel_width", self.width_spin)
        )
        old_value = float(self.app_state.get(key, 0.0))
        new_value = float(self._from_display_units(display_value))
        if self.app_state.get("aspect_ratio_locked", True) and old_value > 0:
            scaled = float(self.app_state.get(other_key, 0.0)) * new_value / old_value
            with QSignalBlocker(other_spin):
                other_spin.setValue(self._to_display_units(scaled))
            self.app_state.set(other_key, float(self._from_display_units(other_spin.value())))
        self.app_state.set(key, new_value)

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

        self.grid_rot_row.setVisible(not (is_voronoi or is_stipple))
        self.shape_row.setVisible(not is_voronoi)
        self.rotation_row.setVisible(not is_voronoi)

        self.power_row_widget.setVisible(self.mapping_combo.currentText() == "Power Law")

    def toggle_voronoi_controls(self) -> None:
        """Backwards-compatible alias delegating to update_shape_controls_visibility."""
        self.update_shape_controls_visibility()

    def on_grid_type_changed(self, grid_type: str) -> None:
        self.app_state.set("grid_type", grid_type)
        self.update_shape_controls_visibility()
        self._update_mode_dependent_controls()

    def _on_solver_mode_changed(self, mode: str) -> None:
        self.app_state.set("solver_mode", mode)
        self._update_mode_dependent_controls()

    def _update_mode_dependent_controls(self) -> None:
        """Explain what the solver mode does on this grid and disable options that don't apply."""
        grid = self.grid_combo.currentText()
        mode = self.solver_mode_combo.currentText()
        if mode == "Error-Diffused" and grid not in ("Square", "Hexagonal"):
            hint = "Error diffusion needs a Square or Hexagonal grid, so this grid uses Area-Preserving."
        elif mode == "Relaxed (Lloyd/Force)" and grid not in ("Voronoi", "Adaptive Stipple"):
            hint = "Relaxing only moves Voronoi and Stipple seeds; this grid is already evenly spaced."
        else:
            hint = _SOLVER_MODE_HINTS.get(mode, "")
        self.solver_mode_hint.setText(hint)

        forced = {"Standard": False, "Area-Preserving": True, "Error-Diffused": True}.get(mode)
        with QSignalBlocker(self.area_prop_check):
            self.area_prop_check.setChecked(
                forced if forced is not None else bool(self.app_state.get("area_proportional", True))
            )
        self.area_prop_check.setEnabled(forced is None)

        partial_applies = grid not in ("Voronoi", "Adaptive Stipple")
        self.include_partial_check.setEnabled(partial_applies)
        self.include_partial_check.setToolTip(
            "Keep holes that cross the panel edge; they are cut off at the edge."
            if partial_applies
            else "Voronoi cells and stipple dots always stay inside the border."
        )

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
            self.custom_shape_label.setText(str(shape.get("name", "Custom")))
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

        self.open_action = QAction("Open Image...", self)
        self.open_action.setShortcut("Ctrl+O")
        self.open_action.triggered.connect(self.open_image)
        file_menu.addAction(self.open_action)

        self.save_project_action = QAction("Save Project...", self)
        self.save_project_action.setShortcut("Ctrl+S")
        self.save_project_action.triggered.connect(self.save_project)
        file_menu.addAction(self.save_project_action)

        self.load_project_action = QAction("Load Project...", self)
        self.load_project_action.setShortcut("Ctrl+L")
        self.load_project_action.triggered.connect(self.load_project)
        file_menu.addAction(self.load_project_action)

        file_menu.addSeparator()

        self.export_svg_action = QAction("Export SVG...", self)
        self.export_svg_action.setShortcut("Ctrl+Shift+S")
        self.export_svg_action.triggered.connect(self.export_svg)
        file_menu.addAction(self.export_svg_action)

        self.export_png_action = QAction("Export PNG...", self)
        self.export_png_action.setShortcut("Ctrl+P")
        self.export_png_action.triggered.connect(self.export_png)
        file_menu.addAction(self.export_png_action)

        self.export_dxf_action = QAction("Export DXF...", self)
        self.export_dxf_action.setShortcut("Ctrl+D")
        self.export_dxf_action.triggered.connect(self.export_dxf)
        file_menu.addAction(self.export_dxf_action)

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

    def create_tool_bar(self) -> None:
        """Toolbar with the main file actions, so they are one click away."""
        toolbar = QToolBar("Main Toolbar", self)
        toolbar.setObjectName("MainToolBar")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(16, 16))
        toolbar.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            if self._icon_family
            else Qt.ToolButtonStyle.ToolButtonTextOnly
        )
        toolbar.addAction(self.open_action)
        toolbar.widgetForAction(self.open_action).setObjectName("PrimaryAction")
        toolbar.addSeparator()
        toolbar.addAction(self.save_project_action)
        toolbar.addAction(self.load_project_action)
        toolbar.addSeparator()
        toolbar.addAction(self.export_svg_action)
        toolbar.addAction(self.export_dxf_action)
        toolbar.addAction(self.export_png_action)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        self.theme_toggle_action = QAction(self)
        self.theme_toggle_action.triggered.connect(self.toggle_theme)
        toolbar.addAction(self.theme_toggle_action)
        for action in toolbar.actions():
            action.setIconVisibleInMenu(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        self._refresh_theme_widgets()

    def toggle_theme(self) -> None:
        theme = "Light" if self.app_state.get("theme") == "Dark" else "Dark"
        self.apply_theme(theme)
        QSettings("Holio", "Holio").setValue("theme", theme)

    def _refresh_theme_widgets(self) -> None:
        """Recolor glyph icons and relabel the theme toggle after a theme change."""
        if not hasattr(self, "theme_toggle_action"):
            return
        dark = self.app_state.get("theme") == "Dark"
        self.theme_toggle_action.setText("Light mode" if dark else "Dark mode")
        self.theme_toggle_action.setToolTip(
            "Switch to the light theme" if dark else "Switch to the dark theme"
        )
        if not self._icon_family:
            return
        colors = _DARK_COLORS if dark else _LIGHT_COLORS
        for action, glyph, color in (
            (self.open_action, "open", "#ffffff"),
            (self.save_project_action, "save", colors["text"]),
            (self.load_project_action, "load", colors["text"]),
            (self.export_svg_action, "export", colors["text"]),
            (self.export_dxf_action, "export", colors["text"]),
            (self.export_png_action, "export", colors["text"]),
            (self.theme_toggle_action, "light" if dark else "dark", colors["text"]),
        ):
            action.setIcon(_glyph_icon(_GLYPHS[glyph], color, self._icon_family))
        self.empty_icon.setPixmap(
            _glyph_icon(_GLYPHS["photo"], colors["muted"], self._icon_family, size=56).pixmap(56, 56)
        )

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
        if file_name:
            self._load_image(file_name)

    def _load_image(self, file_name: str) -> None:
        try:
            img = self._safe_open_image(file_name)
            self.app_state.current_image = img
            self.auto_detect_panel_size()
            self.display_image(self.app_state.current_image, self.original_image_label)
            self._update_image_captions()
            self.process_image()
            self.status_bar.showMessage(f"Loaded: {os.path.basename(file_name)}")
            self._last_image_path = file_name
            self._analytics_event("open_image")
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to load image: {exc}")
            self.progress_bar.setVisible(False)

    def _update_image_captions(self) -> None:
        img = self.app_state.current_image
        if img is not None:
            self.original_caption.setText(f"Original  ·  {img.width} × {img.height} px")

    @staticmethod
    def _dropped_image_path(event) -> str | None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = urls[0].toLocalFile()
        return path if os.path.splitext(path)[1].lower() in _DROPPABLE_IMAGE_EXTENSIONS else None

    def dragEnterEvent(self, event) -> None:
        if self._dropped_image_path(event):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        path = self._dropped_image_path(event)
        if path:
            event.acceptProposedAction()
            self._load_image(path)
        else:
            super().dropEvent(event)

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

    def display_image(self, pil_image, label: QLabel) -> None:
        """Display a PIL image in one of the preview labels (aspect ratio always preserved)."""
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
            if self._fit_mode:
                self.fit_to_window()
            else:
                self.update_zoom_display()
            return

        if isinstance(label, _PreviewLabel):
            label.set_source_pixmap(pixmap)
        else:
            label.setPixmap(
                pixmap.scaled(
                    label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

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

        theme = self.app_state.get("theme", "Dark")
        self.app_state.update_many(validated["state"], silent=True)
        self.app_state.set("theme", theme, silent=True)
        self.validate_and_clamp_state()
        self._sync_controls_from_state()

        img_path = validated.get("image_path")
        if img_path and os.path.isfile(img_path):
            self.app_state.current_image = self._safe_open_image(img_path)
            self._last_image_path = img_path
            self.display_image(self.app_state.current_image, self.original_image_label)
            self._update_image_captions()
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
        warn_suffix = f"  ·  {result.warnings[0]}" if result.warnings else ""
        self.status_bar.showMessage(f"Pattern ready in {m.solve_time_ms:.0f} ms{warn_suffix}")
        if not result.holes:
            return

        unit_lbl = "mm" if self._is_mm() else '"'
        gap_str = (
            f"{self._to_display_units(m.min_achieved_gap):.3f}{unit_lbl}"
            if m.min_achieved_gap is not None
            else "n/a"
        )
        chip_text = {
            "holes": f"{m.hole_count:,} holes",
            "open": f"{m.open_area_percent:.1f}% open",
            "gap": f"min gap {gap_str}",
            "overlaps": f"{m.overlap_count} overlaps",
            "cut": f"cut {self._to_display_units(m.total_cut_length):,.0f}{unit_lbl}",
        }
        for key, chip in self.metric_chips.items():
            chip.setText(chip_text[key])
            chip.setVisible(True)
        overlaps_chip = self.metric_chips["overlaps"]
        overlaps_chip.setProperty("warn", m.overlap_count > 0)
        overlaps_chip.style().unpolish(overlaps_chip)
        overlaps_chip.style().polish(overlaps_chip)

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
            self._show_canvas_message(
                "No holes for these settings",
                "Try lowering Threshold, raising Fill, or reducing Min Diameter.",
                show_open_button=False,
            )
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
        self.app_state.set("aspect_ratio_locked", self.aspect_lock_check.isChecked(), silent=True)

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

        with QSignalBlocker(self.aspect_lock_check):
            self.aspect_lock_check.setChecked(bool(s.get("aspect_ratio_locked", True)))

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
        with QSignalBlocker(self.threshold_slider):
            self.threshold_slider.setValue(int(s.get("threshold_grayscale", 0)))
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
            str(custom_shape.get("name", "Custom")) if isinstance(custom_shape, dict) else "None"
        )

        # Polar / Voronoi / Moiré
        with QSignalBlocker(self.polar_rings_spin):
            self.polar_rings_spin.setValue(int(s.get("num_rings", 0)))
        with QSignalBlocker(self.polar_rays_spin):
            self.polar_rays_spin.setValue(int(s.get("angular_steps", 0)))
        with QSignalBlocker(self.polar_center_x_spin):
            self.polar_center_x_spin.setValue(float(s.get("polar_center_x", 0.5)))
        with QSignalBlocker(self.polar_center_y_spin):
            self.polar_center_y_spin.setValue(float(s.get("polar_center_y", 0.5)))

        with QSignalBlocker(self.voronoi_seeds_spin):
            self.voronoi_seeds_spin.setValue(int(s.get("voronoi_seeds", 0)))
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
        self._update_mode_dependent_controls()
        for refresh_readout in self._slider_readouts:
            refresh_readout()
        self._update_threshold_hint()
        if any(
            s.get(key, False)
            for key in (
                "apply_equalize",
                "apply_edge_detection",
                "apply_unsharp",
                "apply_emboss",
                "apply_noise_reduction",
            )
        ):
            self.filters_section.set_expanded(True)

    def reset_to_defaults(self) -> None:
        """Reset ALL image, hole, panel, and solver settings cleanly to defaults."""
        current_theme = self.app_state.get("theme", "Dark")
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
        self._refit_timer.stop()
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
        dark = theme == "Dark"
        hints = QApplication.styleHints()
        native = False
        if hasattr(hints, "setColorScheme"):
            wanted = Qt.ColorScheme.Dark if dark else Qt.ColorScheme.Light
            hints.setColorScheme(wanted)
            native = hints.colorScheme() == wanted
        if dark:
            self.setStyleSheet(_DARK_STYLE if native else _DARK_FALLBACK_STYLE + _DARK_STYLE)
        else:
            self.setStyleSheet(_LIGHT_STYLE)
        self.app_state.set("theme", theme, silent=True)
        self._refresh_theme_widgets()

    def open_settings_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Settings")
        form = QFormLayout(dlg)

        theme_combo = QComboBox(dlg)
        theme_combo.addItems(["Light", "Dark"])
        theme_combo.setCurrentText(self.app_state.get("theme", "Dark"))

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
            QSettings("Holio", "Holio").setValue("theme", theme_combo.currentText())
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
