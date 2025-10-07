"""
PyQt6 Main Window for Holio
"""
import sys
import os
import numpy as np
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QSlider, QDoubleSpinBox, QSpinBox,
                             QComboBox, QCheckBox, QGroupBox, QSplitter,
                             QDockWidget, QStatusBar, QMenuBar, QMenu,
                             QFileDialog, QMessageBox, QProgressBar, QScrollArea,
                             QFrame, QToolButton, QSizePolicy, QTextEdit, QDialog, QDialogButtonBox, QFormLayout, QInputDialog)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject, QSize, QEvent, QThread
from PyQt6.QtGui import QPixmap, QImage, QAction, QIcon
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtCore import QUrl

# Import core modules
from core.image_processor import ImageProcessor
from core.hole_generator import HoleGenerator
from core.exporters import Exporters

class AppState(QObject):
    """Application state management"""
    state_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._data = {
            # Panel settings
            'panel_width': 48.0,
            'panel_height': 48.0,

            # Image adjustments
            'brightness': 1.0,
            'contrast': 1.0,
            'sharpness': 1.0,
            'saturation': 1.0,
            'gamma': 1.0,
            'blur_radius': 0.0,

            # Filters
            'apply_equalize': False,
            'apply_unsharp': False,
            'unsharp_radius': 2.0,
            'unsharp_percent': 150,
            'unsharp_threshold': 3,
            'apply_edge_detection': False,
            'edge_detection_type': 'Sobel',
            'edge_detection_strength': 0.5,
            'apply_emboss': False,
            'emboss_strength': 0.5,
            'emboss_direction': 'North',
            'apply_noise_reduction': False,
            'noise_reduction_type': 'Median',
            'noise_reduction_strength': 0.5,

            # Hole settings
            'border_distance': 0.25,
            'min_gap': 0.08,
            'min_d': 0.1,
            'max_d': 0.5,
            'dark_percent': 5.0,
            'light_percent': 5.0,
            'threshold_grayscale': 0,
            'larger_for': 'Darker areas',
            'include_partial': False,
            'grid_type': 'Square',
            'mode': 'Auto (best fit)',
            'mapping_type': 'Linear',
            'shape_type': 'Circle',
            'num_sides': 6,
            'rotation_angle': 0.0,
            'power_exponent': 2.0,

            # Grid specific
            'num_rings': 20,
            'angular_steps': 36,
            'polar_center_x': 0.5,
            'polar_center_y': 0.5,
            'voronoi_seeds': 2500,
            'voronoi_min_scale': 0.3,
            'voronoi_max_scale': 0.8,
            'moire_frequency1': 50,
            'moire_frequency2': 52,
            'moire_angle1': 0.0,
            'moire_angle2': 5.0,
            'moire_blend_mode': 'Multiply',

            # Custom shapes
            'custom_svg_shapes': [],
            'selected_custom_shape': None,

            # UI settings
            'aspect_ratio_locked': True,
            'units': 'Inches',
            'border_distance': 0.25,
            # App settings
            'theme': 'Light',
            'analytics_enabled': False,
        }

        # Current image data
        self.current_image = None
        self.processed_image = None
        self.holes_data = []

        # Attempt to override defaults from optional defaults.json
        try:
            base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
        except Exception:
            base_path = os.path.abspath('.')
        defaults_path = os.path.join(base_path, 'defaults.json')
        if os.path.exists(defaults_path):
            try:
                import json
                with open(defaults_path, 'r', encoding='utf-8') as f:
                    overrides = json.load(f)
                if isinstance(overrides, dict):
                    for k, v in overrides.items():
                        if k in self._data:
                            self._data[k] = v
            except Exception:
                pass

    def get(self, key, default=None):
        return self._data.get(key, default)

    def set(self, key, value):
        if self._data.get(key) != value:
            self._data[key] = value
            self.state_changed.emit()

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self.set(key, value)

class HolioMainWindow(QMainWindow):
    """Main application window"""

    def __init__(self):
        super().__init__()
        self.app_state = AppState()
        self.image_processor = ImageProcessor()
        self.hole_generator = HoleGenerator()
        self.exporters = Exporters()

        self.app_state.state_changed.connect(self.on_state_changed)

        self.init_ui()
        self.create_menu_bar()
        self.create_status_bar()

    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Holio - Image to Hole Mapping")
        self.setGeometry(100, 100, 1400, 900)

        # Set window icon (PyInstaller-aware)
        try:
            base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
        except Exception:
            base_path = os.path.abspath('.')
        icon_path = os.path.join(base_path, 'icon.ico')
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Main layout with splitter
        main_layout = QVBoxLayout(central_widget)

        # Create splitter for collapsible top section
        self.main_splitter = QSplitter(Qt.Orientation.Vertical)
        main_layout.addWidget(self.main_splitter)

        # Top section - Two smaller images (collapsible)
        self.create_top_images_section()
        self.main_splitter.addWidget(self.top_images_widget)

        # Bottom section - Full width scrollable final image
        self.create_final_image_section()
        self.main_splitter.addWidget(self.final_image_scroll)

        # Set initial splitter proportions
        self.main_splitter.setStretchFactor(0, 0)  # Top section doesn't stretch
        self.main_splitter.setStretchFactor(1, 1)  # Bottom section stretches to fill space

        # Create control panel (dockable)
        self.create_control_panel()

        # Apply theme at startup
        self.apply_theme(self.app_state.get('theme', 'Light'))

    def create_top_images_section(self):
        """Create the top section with two smaller images"""
        self.top_images_widget = QWidget()
        main_layout = QVBoxLayout(self.top_images_widget)

        # Header with collapse button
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

        # Images container
        self.images_container = QWidget()
        top_layout = QHBoxLayout(self.images_container)

        # Left image - Original greyscale with filters
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        # Header label
        lock_layout = QHBoxLayout()
        lock_layout.addWidget(QLabel("Original Image"))
        lock_layout.addStretch()
        left_layout.addLayout(lock_layout)

        self.original_image_label = QLabel("")
        self.original_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.original_image_label.setMinimumSize(200, 150)
        self.original_image_label.setStyleSheet("")
        left_layout.addWidget(self.original_image_label)

        # Right image - Processed image
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.addWidget(QLabel("Processed Image"))

        self.processed_image_label = QLabel("")
        self.processed_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.processed_image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.processed_image_label.setMinimumSize(200, 150)
        self.processed_image_label.setStyleSheet("")
        right_layout.addWidget(self.processed_image_label)

        top_layout.addWidget(left_widget)
        top_layout.addWidget(right_widget)

        main_layout.addWidget(self.images_container)

    def create_final_image_section(self):
        """Create the bottom section with scrollable full-width final image"""
        self.final_image_scroll = QScrollArea()
        self.final_image_scroll.setWidgetResizable(True)
        self.final_image_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.final_image_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.final_image_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.final_image_scroll.installEventFilter(self)

        # Create container widget for the scroll area
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)

        # Header with zoom controls
        header_layout = QHBoxLayout()
        header_layout.addWidget(QLabel("Final Holio Image (Perforation Pattern)"))

        # Zoom controls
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

        # Fullscreen button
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
        self.final_image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.final_image_label.setMinimumSize(400, 300)
        self.final_image_label.setStyleSheet("")
        # Enable mouse wheel zooming
        self.final_image_label.setMouseTracking(True)
        self.final_image_label.wheelEvent = self.final_image_wheel_event
        scroll_layout.addWidget(self.final_image_label)

        self.final_image_scroll.setWidget(scroll_widget)

        # Initialize zoom level
        self.zoom_level = 1.0
        self.original_pixmap = None

    def open_fullscreen_view(self):
        """Open the perforated image in a fullscreen popup window"""
        if not self.original_pixmap:
            return

        class FullscreenImageWindow(QWidget):
            def __init__(self, pixmap: QPixmap, parent=None):
                super().__init__(parent)
                self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
                self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
                self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
                self.setCursor(Qt.CursorShape.ArrowCursor)

                layout = QVBoxLayout(self)
                layout.setContentsMargins(0, 0, 0, 0)

                self.label = QLabel()
                self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.label.setStyleSheet("background: #000;")
                layout.addWidget(self.label)

                self._original = pixmap
                self._zoom = 1.0
                self._fit_to_screen()

            def _fit_to_screen(self):
                if not self._original:
                    return
                available = self.size()
                if available.width() <= 0 or available.height() <= 0:
                    available = self.screen().size() if self.screen() else QSize(1920, 1080)
                scaled = self._original.scaled(available, Qt.AspectRatioMode.KeepAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation)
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

    def zoom_in(self):
        """Zoom in on the final image"""
        if self.original_pixmap:
            self.zoom_level *= 1.2
            self.final_image_scroll.ensureWidgetVisible(self.final_image_label)
            self.update_zoom_display()

    def zoom_out(self):
        """Zoom out on the final image"""
        if self.original_pixmap:
            self.zoom_level /= 1.2
            self.zoom_level = max(0.1, self.zoom_level)  # Minimum zoom
            self.final_image_scroll.ensureWidgetVisible(self.final_image_label)
            self.update_zoom_display()

    def fit_to_window(self):
        """Fit the image to the available window space"""
        if self.original_pixmap and self.final_image_scroll:
            available_size = self.final_image_scroll.size()
            image_size = self.original_pixmap.size()

            scale_x = available_size.width() / image_size.width()
            scale_y = available_size.height() / image_size.height()
            self.zoom_level = min(scale_x, scale_y)
            self.update_zoom_display()

    def update_zoom_display(self):
        """Update the zoom level display and apply zoom to image"""
        if self.original_pixmap:
            # Update zoom label
            self.zoom_label.setText(f"{self.zoom_level:.0%}")

            # Apply zoom to image
            original_size = self.original_pixmap.size()
            zoomed_width = int(original_size.width() * self.zoom_level)
            zoomed_height = int(original_size.height() * self.zoom_level)
            zoomed_size = QSize(zoomed_width, zoomed_height)

            scaled_pixmap = self.original_pixmap.scaled(zoomed_size,
                                                      Qt.AspectRatioMode.KeepAspectRatio,
                                                      Qt.TransformationMode.SmoothTransformation)
            self.final_image_label.setPixmap(scaled_pixmap)

    def final_image_wheel_event(self, event):
        """Handle mouse wheel events for zooming"""
        if event.angleDelta().y() > 0:
            self.zoom_in()
        else:
            self.zoom_out()

    def validate_hole_constraints(self):
        """Validate that hole constraints are met"""
        min_gap = self.app_state['min_gap']
        max_d = self.app_state['max_d']
        min_d = self.app_state['min_d']

        # Check minimum hole size
        if min_d <= 0:
            QMessageBox.warning(self, "Invalid Hole Size",
                              "Minimum hole diameter must be greater than 0.")
            return False

        # Check maximum hole size
        if max_d <= min_d:
            QMessageBox.warning(self, "Invalid Hole Size",
                              "Maximum hole diameter must be greater than minimum hole diameter.")
            return False

        # Check minimum distance constraint
        min_required_spacing = max_d + min_gap
        panel_width = self.app_state['panel_width']
        panel_height = self.app_state['panel_height']

        # Calculate maximum holes that can fit with minimum spacing
        max_cols = int(panel_width // min_required_spacing) + 1
        max_rows = int(panel_height // min_required_spacing) + 1

        if max_cols < 2 or max_rows < 2:
            QMessageBox.warning(self, "Hole Spacing Constraint",
                              f"Panel size is too small for current hole settings.\n"
                              f"Minimum required spacing: {min_required_spacing:.3f} inches\n"
                              f"Panel size: {panel_width:.1f}\" x {panel_height:.1f}\"\n"
                              f"Consider increasing panel size or reducing hole sizes.")
            return False

        return True

    def validate_and_clamp_state(self):
        """Centralized clamping of state values to safe ranges."""
        s = self.app_state
        # Panel
        s['panel_width'] = max(0.0001, float(s['panel_width']))
        s['panel_height'] = max(0.0001, float(s['panel_height']))
        s['border_distance'] = max(0.0, float(s['border_distance']))
        # Holes
        s['min_gap'] = max(0.0, float(s['min_gap']))
        s['min_d'] = max(0.0001, float(s['min_d']))
        s['max_d'] = max(s['min_d'] + 1e-6, float(s['max_d']))
        # Image adjustments
        for k in ['brightness','contrast','sharpness','saturation','gamma']:
            try:
                s[k] = float(s.get(k, 1.0))
            except Exception:
                s[k] = 1.0
        s['blur_radius'] = max(0.0, float(s.get('blur_radius', 0.0)))
        # Filters
        s['unsharp_radius'] = max(0.0, float(s.get('unsharp_radius', 2.0)))
        s['unsharp_percent'] = max(0, int(s.get('unsharp_percent', 150)))
        s['unsharp_threshold'] = max(0, int(s.get('unsharp_threshold', 3)))
        s['edge_detection_strength'] = min(1.0, max(0.0, float(s.get('edge_detection_strength', 0.5))))
        s['emboss_strength'] = min(1.0, max(0.0, float(s.get('emboss_strength', 0.5))))
        # Grid specifics
        s['num_rings'] = max(1, int(s.get('num_rings', 20)))
        s['angular_steps'] = max(3, int(s.get('angular_steps', 36)))
        s['polar_center_x'] = min(1.0, max(0.0, float(s.get('polar_center_x', 0.5))))
        s['polar_center_y'] = min(1.0, max(0.0, float(s.get('polar_center_y', 0.5))))
        s['voronoi_seeds'] = max(1, int(s.get('voronoi_seeds', 2500)))
        s['voronoi_min_scale'] = min(1.0, max(0.0, float(s.get('voronoi_min_scale', 0.3))))
        s['voronoi_max_scale'] = min(1.0, max(s['voronoi_min_scale'], float(s.get('voronoi_max_scale', 0.8))))
        s['power_exponent'] = max(0.1, float(s.get('power_exponent', 2.0)))
        s['grid_rotation_degrees'] = float(s.get('grid_rotation_degrees', 0.0))
        # Fill percent
        v = float(getattr(self.hole_generator, 'fill_percent_value', 100.0))
        self.hole_generator.fill_percent_value = min(100.0, max(0.0, v))

    def toggle_preview_collapse(self):
        """Toggle the preview images section visibility"""
        collapsed = self.collapse_button.isChecked()
        self.images_container.setVisible(not collapsed)

        if collapsed:
            self.collapse_button.setText("▼ Expand")
            # Save current sizes and collapse
            self.saved_sizes = self.main_splitter.sizes()
            self.main_splitter.setSizes([0, sum(self.saved_sizes)])
        else:
            self.collapse_button.setText("▲ Collapse")
            # Restore previous sizes if available
            if hasattr(self, 'saved_sizes') and self.saved_sizes:
                self.main_splitter.setSizes(self.saved_sizes)

    def create_control_panel(self):
        """Create the dockable control panel"""
        self.control_dock = QDockWidget("Controls", self)
        self.control_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea |
                                         Qt.DockWidgetArea.RightDockWidgetArea)

        control_container = QWidget()
        control_layout = QVBoxLayout(control_container)

        # Panel Size section
        panel_group = QGroupBox("Panel Size")
        panel_layout = QVBoxLayout(panel_group)

        # Units selector
        units_layout = QHBoxLayout()
        units_label = QLabel("Units:")
        units_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        units_layout.addWidget(units_label)
        units_layout.addStretch()
        self.units_combo = QComboBox()
        self.units_combo.addItems(['Inches', 'mm'])
        self.units_combo.setCurrentText(self.app_state['units'])
        self.units_combo.setFixedWidth(100)
        self.units_combo.currentTextChanged.connect(self.on_units_changed)
        units_layout.addWidget(self.units_combo)
        panel_layout.addLayout(units_layout)

        # Panel width
        width_layout = QHBoxLayout()
        width_label = QLabel("Width:")
        width_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        width_layout.addWidget(width_label)
        width_layout.addStretch()
        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(0.0001, 1000.0 * 25.4)
        self.width_spin.setValue(self._get_distance('panel_width'))
        self.width_spin.setSingleStep(0.0001)
        self.width_spin.setDecimals(4)
        self.width_spin.setFixedWidth(100)
        self.width_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.width_spin.setSuffix('"')
        self.width_spin.setToolTip("Panel width. Units follow selection (Inches/mm).")
        self.width_spin.valueChanged.connect(lambda v: self._set_distance('panel_width', v))
        width_layout.addWidget(self.width_spin)
        panel_layout.addLayout(width_layout)

        # Panel height
        height_layout = QHBoxLayout()
        height_label = QLabel("Height:")
        height_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        height_layout.addWidget(height_label)
        height_layout.addStretch()
        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(0.0001, 1000.0 * 25.4)
        self.height_spin.setValue(self._get_distance('panel_height'))
        self.height_spin.setSingleStep(0.0001)
        self.height_spin.setDecimals(4)
        self.height_spin.setFixedWidth(100)
        self.height_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.height_spin.setSuffix('"')
        self.height_spin.setToolTip("Panel height. Units follow selection (Inches/mm).")
        self.height_spin.valueChanged.connect(lambda v: self._set_distance('panel_height', v))
        height_layout.addWidget(self.height_spin)
        panel_layout.addLayout(height_layout)

        # Panel border minimum
        border_layout = QHBoxLayout()
        border_label = QLabel("Border Min:")
        border_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        border_layout.addWidget(border_label)
        border_layout.addStretch()
        self.border_spin = QDoubleSpinBox()
        self.border_spin.setRange(0.0001, 10.0 * 25.4)
        self.border_spin.setValue(self._get_distance('border_distance'))
        self.border_spin.setSingleStep(0.0001)
        self.border_spin.setDecimals(4)
        self.border_spin.setFixedWidth(100)
        self.border_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.border_spin.setSuffix('"')
        self.border_spin.setToolTip("Minimum border clearance around panel edges.")
        self.border_spin.valueChanged.connect(lambda v: self._set_distance('border_distance', v))
        border_layout.addWidget(self.border_spin)
        panel_layout.addLayout(border_layout)

        # Aspect lock button at bottom of Panel Size section
        aspect_row = QHBoxLayout()
        aspect_row.addStretch()
        self.aspect_lock_button = QPushButton("Lock Aspect")
        self.aspect_lock_button.setCheckable(True)
        self.aspect_lock_button.setChecked(self.app_state['aspect_ratio_locked'])
        self.aspect_lock_button.clicked.connect(self.toggle_aspect_lock)
        # Set initial text based on state
        self.aspect_lock_button.setText("Lock Aspect" if self.app_state['aspect_ratio_locked'] else "Unlock Aspect")
        aspect_row.addWidget(self.aspect_lock_button)
        panel_layout.addLayout(aspect_row)

        control_layout.addWidget(panel_group)

        # Image Adjustments section
        adjustments_group = QGroupBox("Image Adjustments")
        adjustments_layout = QVBoxLayout(adjustments_group)

        # Brightness
        bright_layout = QHBoxLayout()
        bright_label = QLabel("Brightness:")
        bright_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        bright_layout.addWidget(bright_label)
        bright_layout.addStretch()
        self.brightness_slider = QSlider(Qt.Orientation.Horizontal)
        self.brightness_slider.setRange(10, 300)  # 0.1-3.0 scaled
        self.brightness_slider.setValue(int(self.app_state['brightness'] * 100))
        self.brightness_slider.setFixedWidth(150)
        self.brightness_slider.valueChanged.connect(self.update_brightness)
        bright_layout.addWidget(self.brightness_slider)
        adjustments_layout.addLayout(bright_layout)

        # Contrast
        contrast_layout = QHBoxLayout()
        contrast_label = QLabel("Contrast:")
        contrast_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        contrast_layout.addWidget(contrast_label)
        contrast_layout.addStretch()
        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(10, 300)
        self.contrast_slider.setValue(int(self.app_state['contrast'] * 100))
        self.contrast_slider.setFixedWidth(150)
        self.contrast_slider.valueChanged.connect(self.update_contrast)
        contrast_layout.addWidget(self.contrast_slider)
        adjustments_layout.addLayout(contrast_layout)

        # Sharpness
        sharpness_layout = QHBoxLayout()
        sharpness_label = QLabel("Sharpness:")
        sharpness_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        sharpness_layout.addWidget(sharpness_label)
        sharpness_layout.addStretch()
        self.sharpness_slider = QSlider(Qt.Orientation.Horizontal)
        self.sharpness_slider.setRange(10, 300)
        self.sharpness_slider.setValue(int(self.app_state['sharpness'] * 100))
        self.sharpness_slider.setFixedWidth(150)
        self.sharpness_slider.valueChanged.connect(self.update_sharpness)
        sharpness_layout.addWidget(self.sharpness_slider)
        adjustments_layout.addLayout(sharpness_layout)

        # Saturation
        saturation_layout = QHBoxLayout()
        saturation_label = QLabel("Saturation:")
        saturation_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        saturation_layout.addWidget(saturation_label)
        saturation_layout.addStretch()
        self.saturation_slider = QSlider(Qt.Orientation.Horizontal)
        self.saturation_slider.setRange(0, 300)  # 0.0-3.0 scaled
        self.saturation_slider.setValue(int(self.app_state['saturation'] * 100))
        self.saturation_slider.setFixedWidth(150)
        self.saturation_slider.valueChanged.connect(self.update_saturation)
        saturation_layout.addWidget(self.saturation_slider)
        adjustments_layout.addLayout(saturation_layout)

        # Blur radius
        blur_layout = QHBoxLayout()
        blur_label = QLabel("Blur Radius:")
        blur_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        blur_layout.addWidget(blur_label)
        blur_layout.addStretch()
        self.blur_spin = QDoubleSpinBox()
        self.blur_spin.setRange(0.0, 20.0)
        self.blur_spin.setDecimals(2)
        self.blur_spin.setSingleStep(0.1)
        self.blur_spin.setValue(self.app_state.get('blur_radius', 0.0))
        self.blur_spin.setFixedWidth(100)
        self.blur_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.blur_spin.valueChanged.connect(lambda v: self.app_state.set('blur_radius', v))
        blur_layout.addWidget(self.blur_spin)
        adjustments_layout.addLayout(blur_layout)

        # Gamma
        gamma_layout = QHBoxLayout()
        gamma_label = QLabel("Gamma:")
        gamma_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        gamma_layout.addWidget(gamma_label)
        gamma_layout.addStretch()
        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setRange(0.10, 4.0)
        self.gamma_spin.setDecimals(2)
        self.gamma_spin.setSingleStep(0.05)
        self.gamma_spin.setValue(self.app_state.get('gamma', 1.0))
        self.gamma_spin.setFixedWidth(100)
        self.gamma_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.gamma_spin.valueChanged.connect(lambda v: self.app_state.set('gamma', v))
        gamma_layout.addWidget(self.gamma_spin)
        adjustments_layout.addLayout(gamma_layout)

        control_layout.addWidget(adjustments_group)

        # Filters section
        filters_group = QGroupBox("Filters")
        filters_layout = QVBoxLayout(filters_group)

        # Equalize
        self.equalize_check = QCheckBox("Histogram Equalization")
        self.equalize_check.setChecked(self.app_state['apply_equalize'])
        self.equalize_check.stateChanged.connect(lambda: self.app_state.set('apply_equalize', self.equalize_check.isChecked()))
        filters_layout.addWidget(self.equalize_check)

        # Edge Detection
        self.edge_detection_check = QCheckBox("Edge Detection")
        self.edge_detection_check.setChecked(self.app_state['apply_edge_detection'])
        self.edge_detection_check.stateChanged.connect(self.toggle_edge_detection)
        filters_layout.addWidget(self.edge_detection_check)

        # Edge detection type (initially hidden)
        self.edge_type_combo = QComboBox()
        self.edge_type_combo.addItems(['Sobel', 'Laplacian', 'Canny'])
        self.edge_type_combo.setCurrentText(self.app_state['edge_detection_type'])
        self.edge_type_combo.currentTextChanged.connect(lambda t: self.app_state.set('edge_detection_type', t))
        self.edge_type_combo.setVisible(False)
        filters_layout.addWidget(self.edge_type_combo)

        # Edge detection strength
        self.edge_strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.edge_strength_slider.setRange(0, 100)
        self.edge_strength_slider.setValue(int(self.app_state['edge_detection_strength'] * 100))
        self.edge_strength_slider.valueChanged.connect(lambda v: self.app_state.set('edge_detection_strength', v / 100.0))
        self.edge_strength_slider.setVisible(False)
        filters_layout.addWidget(self.edge_strength_slider)

        # Unsharp Mask
        self.unsharp_check = QCheckBox("Unsharp Mask")
        self.unsharp_check.setChecked(self.app_state.get('apply_unsharp', False))
        self.unsharp_check.stateChanged.connect(self.toggle_unsharp)
        filters_layout.addWidget(self.unsharp_check)

        unsharp_params_layout = QHBoxLayout()
        self.unsharp_radius_spin = QDoubleSpinBox()
        self.unsharp_radius_spin.setRange(0.1, 10.0)
        self.unsharp_radius_spin.setDecimals(2)
        self.unsharp_radius_spin.setSingleStep(0.1)
        self.unsharp_radius_spin.setValue(self.app_state.get('unsharp_radius', 2.0))
        self.unsharp_radius_spin.setFixedWidth(90)
        self.unsharp_radius_spin.valueChanged.connect(lambda v: self.app_state.set('unsharp_radius', v))
        unsharp_params_layout.addWidget(QLabel("Radius"))
        unsharp_params_layout.addWidget(self.unsharp_radius_spin)

        self.unsharp_percent_spin = QSpinBox()
        self.unsharp_percent_spin.setRange(0, 500)
        self.unsharp_percent_spin.setValue(self.app_state.get('unsharp_percent', 150))
        self.unsharp_percent_spin.setFixedWidth(80)
        self.unsharp_percent_spin.valueChanged.connect(lambda v: self.app_state.set('unsharp_percent', v))
        unsharp_params_layout.addWidget(QLabel("Percent"))
        unsharp_params_layout.addWidget(self.unsharp_percent_spin)

        self.unsharp_threshold_spin = QSpinBox()
        self.unsharp_threshold_spin.setRange(0, 255)
        self.unsharp_threshold_spin.setValue(self.app_state.get('unsharp_threshold', 3))
        self.unsharp_threshold_spin.setFixedWidth(80)
        self.unsharp_threshold_spin.valueChanged.connect(lambda v: self.app_state.set('unsharp_threshold', v))
        unsharp_params_layout.addWidget(QLabel("Thresh"))
        unsharp_params_layout.addWidget(self.unsharp_threshold_spin)
        filters_layout.addLayout(unsharp_params_layout)
        # initial visibility
        for idx in range(unsharp_params_layout.count()):
            w = unsharp_params_layout.itemAt(idx).widget()
            if w:
                w.setVisible(self.unsharp_check.isChecked())

        # Emboss
        self.emboss_check = QCheckBox("Emboss")
        self.emboss_check.setChecked(self.app_state.get('apply_emboss', False))
        self.emboss_check.stateChanged.connect(self.toggle_emboss)
        filters_layout.addWidget(self.emboss_check)

        emboss_row = QHBoxLayout()
        self.emboss_strength_spin = QDoubleSpinBox()
        self.emboss_strength_spin.setRange(0.0, 1.0)
        self.emboss_strength_spin.setDecimals(2)
        self.emboss_strength_spin.setSingleStep(0.05)
        self.emboss_strength_spin.setValue(self.app_state.get('emboss_strength', 0.5))
        self.emboss_strength_spin.setFixedWidth(90)
        self.emboss_strength_spin.valueChanged.connect(lambda v: self.app_state.set('emboss_strength', v))
        emboss_row.addWidget(QLabel("Strength"))
        emboss_row.addWidget(self.emboss_strength_spin)

        self.emboss_dir_combo = QComboBox()
        self.emboss_dir_combo.addItems(['North', 'North-East', 'East', 'South-East', 'South', 'South-West', 'West', 'North-West'])
        self.emboss_dir_combo.setCurrentText(self.app_state.get('emboss_direction', 'North'))
        self.emboss_dir_combo.currentTextChanged.connect(lambda t: self.app_state.set('emboss_direction', t))
        emboss_row.addWidget(QLabel("Direction"))
        emboss_row.addWidget(self.emboss_dir_combo)
        filters_layout.addLayout(emboss_row)
        for idx in range(emboss_row.count()):
            w = emboss_row.itemAt(idx).widget()
            if w:
                w.setVisible(self.emboss_check.isChecked())

        # Noise Reduction
        self.noise_check = QCheckBox("Noise Reduction")
        self.noise_check.setChecked(self.app_state.get('apply_noise_reduction', False))
        self.noise_check.stateChanged.connect(self.toggle_noise_reduction)
        filters_layout.addWidget(self.noise_check)

        noise_row = QHBoxLayout()
        self.noise_type_combo = QComboBox()
        self.noise_type_combo.addItems(['Median', 'Bilateral'])
        self.noise_type_combo.setCurrentText(self.app_state.get('noise_reduction_type', 'Median'))
        self.noise_type_combo.currentTextChanged.connect(lambda t: self.app_state.set('noise_reduction_type', t))
        noise_row.addWidget(QLabel("Type"))
        noise_row.addWidget(self.noise_type_combo)

        self.noise_strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.noise_strength_slider.setRange(0, 100)
        self.noise_strength_slider.setValue(int(self.app_state.get('noise_reduction_strength', 0.5) * 100))
        self.noise_strength_slider.setFixedWidth(120)
        self.noise_strength_slider.valueChanged.connect(lambda v: self.app_state.set('noise_reduction_strength', v / 100.0))
        noise_row.addWidget(QLabel("Strength"))
        noise_row.addWidget(self.noise_strength_slider)
        filters_layout.addLayout(noise_row)
        for idx in range(noise_row.count()):
            w = noise_row.itemAt(idx).widget()
            if w:
                w.setVisible(self.noise_check.isChecked())

        control_layout.addWidget(filters_group)

        # Hole Settings section
        hole_group = QGroupBox("Hole Settings")
        hole_layout = QVBoxLayout(hole_group)

        # Grid type
        grid_layout = QHBoxLayout()
        grid_label = QLabel("Grid Type:")
        grid_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(grid_label)
        grid_layout.addStretch()
        self.grid_combo = QComboBox()
        self.grid_combo.addItems(['Square', 'Hexagonal', 'Polar', 'Voronoi', 'Moiré'])
        self.grid_combo.setCurrentText(self.app_state['grid_type'])
        self.grid_combo.setFixedWidth(100)
        self.grid_combo.currentTextChanged.connect(lambda t: self.on_grid_type_changed(t))
        grid_layout.addWidget(self.grid_combo)
        hole_layout.addLayout(grid_layout)

        # Min/Max diameter
        min_d_layout = QHBoxLayout()
        min_d_label = QLabel("Min Diameter:")
        min_d_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        min_d_layout.addWidget(min_d_label)
        min_d_layout.addStretch()
        self.min_d_spin = QDoubleSpinBox()
        self.min_d_spin.setRange(0.0001, 4.0 * 25.4)
        self.min_d_spin.setValue(self._get_distance('min_d'))
        self.min_d_spin.setSingleStep(0.0001)
        self.min_d_spin.setDecimals(4)
        self.min_d_spin.setFixedWidth(100)
        self.min_d_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.min_d_spin.setSuffix('"')
        self.min_d_spin.setToolTip("Minimum hole diameter. Smaller values produce finer details.")
        self.min_d_spin.valueChanged.connect(lambda v: self._set_distance('min_d', v))
        min_d_layout.addWidget(self.min_d_spin)
        hole_layout.addLayout(min_d_layout)

        max_d_layout = QHBoxLayout()
        max_d_label = QLabel("Max Diameter:")
        max_d_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        max_d_layout.addWidget(max_d_label)
        max_d_layout.addStretch()
        self.max_d_spin = QDoubleSpinBox()
        self.max_d_spin.setRange(0.0001, 4.0 * 25.4)
        self.max_d_spin.setValue(self._get_distance('max_d'))
        self.max_d_spin.setSingleStep(0.0001)
        self.max_d_spin.setDecimals(4)
        self.max_d_spin.setFixedWidth(100)
        self.max_d_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.max_d_spin.setSuffix('"')
        self.max_d_spin.setToolTip("Maximum hole diameter. Larger values increase coverage.")
        self.max_d_spin.valueChanged.connect(lambda v: self._set_distance('max_d', v))
        max_d_layout.addWidget(self.max_d_spin)
        hole_layout.addLayout(max_d_layout)

        # Minimum hole gap
        min_gap_layout = QHBoxLayout()
        min_gap_label = QLabel("Min Gap:")
        min_gap_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        min_gap_layout.addWidget(min_gap_label)
        min_gap_layout.addStretch()
        self.min_gap_spin = QDoubleSpinBox()
        self.min_gap_spin.setRange(0.001, 2.0 * 25.4)
        self.min_gap_spin.setValue(self._get_distance('min_gap'))
        self.min_gap_spin.setSingleStep(0.001)
        self.min_gap_spin.setDecimals(4)
        self.min_gap_spin.setFixedWidth(100)
        self.min_gap_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.min_gap_spin.setSuffix('"')
        self.min_gap_spin.setToolTip("Minimum distance between holes to ensure structural integrity.")
        self.min_gap_spin.valueChanged.connect(lambda v: self._set_distance('min_gap', v))
        min_gap_layout.addWidget(self.min_gap_spin)
        hole_layout.addLayout(min_gap_layout)

        # Mapping type selector
        mapping_row = QHBoxLayout()
        mapping_label = QLabel("Mapping:")
        mapping_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        mapping_row.addWidget(mapping_label)
        mapping_row.addStretch()
        self.mapping_combo = QComboBox()
        self.mapping_combo.addItems(['Linear', 'Quadratic', 'Cubic', 'Square Root', 'Exponential', 'Logarithmic', 'Power Law'])
        self.mapping_combo.setCurrentText(self.app_state.get('mapping_type', 'Linear'))
        self.mapping_combo.setFixedWidth(140)
        self.mapping_combo.setToolTip("Mapping from image brightness to hole size.")
        self.mapping_combo.currentTextChanged.connect(lambda t: self.app_state.set('mapping_type', t))
        mapping_row.addWidget(self.mapping_combo)
        hole_layout.addLayout(mapping_row)

        # Power exponent (only for Power Law)
        power_row = QHBoxLayout()
        power_label = QLabel("Power Exponent:")
        power_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        power_row.addWidget(power_label)
        power_row.addStretch()
        self.power_spin = QDoubleSpinBox()
        self.power_spin.setRange(0.1, 10.0)
        self.power_spin.setDecimals(3)
        self.power_spin.setSingleStep(0.1)
        self.power_spin.setValue(self.app_state.get('power_exponent', 2.0))
        self.power_spin.setFixedWidth(100)
        self.power_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.power_spin.valueChanged.connect(lambda v: self.app_state.set('power_exponent', v))
        power_row.addWidget(self.power_spin)
        hole_layout.addLayout(power_row)

        # Hole shape type
        shape_layout = QHBoxLayout()
        self.shape_label = QLabel("Shape:")
        self.shape_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        shape_layout.addWidget(self.shape_label)
        shape_layout.addStretch()
        self.shape_combo = QComboBox()
        self.shape_combo.addItems(['Circle', 'Polygon', 'Custom'])
        self.shape_combo.setCurrentText(self.app_state['shape_type'])
        self.shape_combo.setFixedWidth(100)
        self.shape_combo.currentTextChanged.connect(lambda t: self.app_state.set('shape_type', t))
        shape_layout.addWidget(self.shape_combo)
        hole_layout.addLayout(shape_layout)

        # Number of sides (for polygons)
        self.sides_container = QWidget()
        self.sides_layout = QHBoxLayout(self.sides_container)
        self.sides_label = QLabel("Sides:")
        self.sides_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.sides_layout.addWidget(self.sides_label)
        self.sides_layout.addStretch()
        self.sides_spin = QSpinBox()
        self.sides_spin.setRange(3, 12)
        self.sides_spin.setValue(self.app_state['num_sides'])
        self.sides_spin.setFixedWidth(100)
        self.sides_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.sides_spin.valueChanged.connect(lambda v: self.app_state.set('num_sides', v))
        self.sides_layout.addWidget(self.sides_spin)
        hole_layout.addWidget(self.sides_container)

        # Hole fill percentage
        fill_layout = QHBoxLayout()
        fill_label = QLabel("Fill %:")
        fill_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        fill_layout.addWidget(fill_label)
        fill_layout.addStretch()
        self.fill_slider = QSlider(Qt.Orientation.Horizontal)
        self.fill_slider.setRange(0, 100)
        self.fill_slider.setValue(int(self.app_state.get('fill_percent', 100.0)))
        self.fill_slider.setFixedWidth(150)
        self.fill_slider.setToolTip("Global fill percentage: limits holes to darker or brighter areas based on mapping.")
        self.fill_slider.valueChanged.connect(self.update_fill_percent)
        fill_layout.addWidget(self.fill_slider)
        hole_layout.addLayout(fill_layout)

        # Polar controls
        self.polar_layout = QVBoxLayout()

        polar_rings_row = QHBoxLayout()
        polar_rings_label = QLabel("Rings:")
        polar_rings_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        polar_rings_row.addWidget(polar_rings_label)
        polar_rings_row.addStretch()
        self.polar_rings_spin = QSpinBox()
        self.polar_rings_spin.setRange(1, 1000)
        self.polar_rings_spin.setValue(self.app_state.get('num_rings', 20))
        self.polar_rings_spin.setFixedWidth(100)
        self.polar_rings_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.polar_rings_spin.valueChanged.connect(lambda v: self.app_state.set('num_rings', v))
        polar_rings_row.addWidget(self.polar_rings_spin)
        self.polar_layout.addLayout(polar_rings_row)

        polar_rays_row = QHBoxLayout()
        polar_rays_label = QLabel("Rays:")
        polar_rays_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        polar_rays_row.addWidget(polar_rays_label)
        polar_rays_row.addStretch()
        self.polar_rays_spin = QSpinBox()
        self.polar_rays_spin.setRange(3, 1000)
        self.polar_rays_spin.setValue(self.app_state.get('angular_steps', 36))
        self.polar_rays_spin.setFixedWidth(100)
        self.polar_rays_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.polar_rays_spin.valueChanged.connect(lambda v: self.app_state.set('angular_steps', v))
        polar_rays_row.addWidget(self.polar_rays_spin)
        self.polar_layout.addLayout(polar_rays_row)

        polar_center_x_row = QHBoxLayout()
        polar_center_x_label = QLabel("Center X:")
        polar_center_x_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        polar_center_x_row.addWidget(polar_center_x_label)
        polar_center_x_row.addStretch()
        self.polar_center_x_spin = QDoubleSpinBox()
        self.polar_center_x_spin.setRange(0.0, 1.0)
        self.polar_center_x_spin.setDecimals(4)
        self.polar_center_x_spin.setSingleStep(0.01)
        self.polar_center_x_spin.setValue(self.app_state.get('polar_center_x', 0.5))
        self.polar_center_x_spin.setFixedWidth(100)
        self.polar_center_x_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.polar_center_x_spin.valueChanged.connect(lambda v: self.app_state.set('polar_center_x', v))
        polar_center_x_row.addWidget(self.polar_center_x_spin)
        self.polar_layout.addLayout(polar_center_x_row)

        polar_center_y_row = QHBoxLayout()
        polar_center_y_label = QLabel("Center Y:")
        polar_center_y_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        polar_center_y_row.addWidget(polar_center_y_label)
        polar_center_y_row.addStretch()
        self.polar_center_y_spin = QDoubleSpinBox()
        self.polar_center_y_spin.setRange(0.0, 1.0)
        self.polar_center_y_spin.setDecimals(4)
        self.polar_center_y_spin.setSingleStep(0.01)
        self.polar_center_y_spin.setValue(self.app_state.get('polar_center_y', 0.5))
        self.polar_center_y_spin.setFixedWidth(100)
        self.polar_center_y_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.polar_center_y_spin.valueChanged.connect(lambda v: self.app_state.set('polar_center_y', v))
        polar_center_y_row.addWidget(self.polar_center_y_spin)
        self.polar_layout.addLayout(polar_center_y_row)

        hole_layout.addLayout(self.polar_layout)

        # Grid rotation control
        grid_rot_row = QHBoxLayout()
        self.grid_rot_label = QLabel("Grid Angle:")
        self.grid_rot_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        grid_rot_row.addWidget(self.grid_rot_label)
        grid_rot_row.addStretch()
        self.grid_rotation_spin = QDoubleSpinBox()
        self.grid_rotation_spin.setRange(-180.0, 180.0)
        self.grid_rotation_spin.setDecimals(2)
        self.grid_rotation_spin.setSingleStep(1.0)
        self.grid_rotation_spin.setValue(self.app_state.get('grid_rotation_degrees', 0.0))
        self.grid_rotation_spin.setFixedWidth(100)
        self.grid_rotation_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.grid_rotation_spin.setSuffix('°')
        self.grid_rotation_spin.valueChanged.connect(lambda v: self.app_state.set('grid_rotation_degrees', v))
        grid_rot_row.addWidget(self.grid_rotation_spin)
        hole_layout.addLayout(grid_rot_row)
        # Voronoi controls
        self.voronoi_layout = QVBoxLayout()

        voro_seed_row = QHBoxLayout()
        voro_seed_label = QLabel("Voronoi Seeds:")
        voro_seed_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        voro_seed_row.addWidget(voro_seed_label)
        voro_seed_row.addStretch()
        self.voronoi_seeds_spin = QSpinBox()
        self.voronoi_seeds_spin.setRange(1, 25000)
        self.voronoi_seeds_spin.setValue(self.app_state.get('voronoi_seeds', 2500))
        self.voronoi_seeds_spin.setFixedWidth(100)
        self.voronoi_seeds_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.voronoi_seeds_spin.valueChanged.connect(lambda v: self.app_state.set('voronoi_seeds', v))
        voro_seed_row.addWidget(self.voronoi_seeds_spin)
        self.voronoi_layout.addLayout(voro_seed_row)

        # Voronoi Min Scale
        voro_min_scale_row = QHBoxLayout()
        voro_min_scale_label = QLabel("Min Scale:")
        voro_min_scale_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        voro_min_scale_row.addWidget(voro_min_scale_label)
        voro_min_scale_row.addStretch()
        self.voronoi_min_scale_spin = QDoubleSpinBox()
        self.voronoi_min_scale_spin.setRange(0.0, 1.0)
        self.voronoi_min_scale_spin.setDecimals(3)
        self.voronoi_min_scale_spin.setSingleStep(0.01)
        self.voronoi_min_scale_spin.setValue(self.app_state.get('voronoi_min_scale', 0.3))
        self.voronoi_min_scale_spin.setFixedWidth(100)
        self.voronoi_min_scale_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.voronoi_min_scale_spin.valueChanged.connect(self.on_voronoi_min_scale_changed)
        voro_min_scale_row.addWidget(self.voronoi_min_scale_spin)
        self.voronoi_layout.addLayout(voro_min_scale_row)

        # Voronoi Max Scale
        voro_max_scale_row = QHBoxLayout()
        voro_max_scale_label = QLabel("Max Scale:")
        voro_max_scale_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        voro_max_scale_row.addWidget(voro_max_scale_label)
        voro_max_scale_row.addStretch()
        self.voronoi_max_scale_spin = QDoubleSpinBox()
        self.voronoi_max_scale_spin.setRange(0.0, 1.0)
        self.voronoi_max_scale_spin.setDecimals(3)
        self.voronoi_max_scale_spin.setSingleStep(0.01)
        self.voronoi_max_scale_spin.setValue(self.app_state.get('voronoi_max_scale', 0.8))
        self.voronoi_max_scale_spin.setFixedWidth(100)
        self.voronoi_max_scale_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.voronoi_max_scale_spin.valueChanged.connect(self.on_voronoi_max_scale_changed)
        voro_max_scale_row.addWidget(self.voronoi_max_scale_spin)
        self.voronoi_layout.addLayout(voro_max_scale_row)

        hole_layout.addLayout(self.voronoi_layout)

        # Moiré controls
        self.moire_layout = QVBoxLayout()

        moire_freq1_row = QHBoxLayout()
        moire_freq1_label = QLabel("Frequency 1:")
        moire_freq1_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        moire_freq1_row.addWidget(moire_freq1_label)
        moire_freq1_row.addStretch()
        self.moire_freq1_spin = QSpinBox()
        self.moire_freq1_spin.setRange(1, 1000)
        self.moire_freq1_spin.setValue(self.app_state.get('moire_frequency1', 50))
        self.moire_freq1_spin.setFixedWidth(100)
        self.moire_freq1_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.moire_freq1_spin.valueChanged.connect(lambda v: self.app_state.set('moire_frequency1', v))
        moire_freq1_row.addWidget(self.moire_freq1_spin)
        self.moire_layout.addLayout(moire_freq1_row)

        moire_freq2_row = QHBoxLayout()
        moire_freq2_label = QLabel("Frequency 2:")
        moire_freq2_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        moire_freq2_row.addWidget(moire_freq2_label)
        moire_freq2_row.addStretch()
        self.moire_freq2_spin = QSpinBox()
        self.moire_freq2_spin.setRange(1, 1000)
        self.moire_freq2_spin.setValue(self.app_state.get('moire_frequency2', 52))
        self.moire_freq2_spin.setFixedWidth(100)
        self.moire_freq2_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.moire_freq2_spin.valueChanged.connect(lambda v: self.app_state.set('moire_frequency2', v))
        moire_freq2_row.addWidget(self.moire_freq2_spin)
        self.moire_layout.addLayout(moire_freq2_row)

        moire_angle1_row = QHBoxLayout()
        moire_angle1_label = QLabel("Angle 1 (°):")
        moire_angle1_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        moire_angle1_row.addWidget(moire_angle1_label)
        moire_angle1_row.addStretch()
        self.moire_angle1_spin = QDoubleSpinBox()
        self.moire_angle1_spin.setRange(-180.0, 180.0)
        self.moire_angle1_spin.setDecimals(2)
        self.moire_angle1_spin.setSingleStep(0.5)
        self.moire_angle1_spin.setValue(self.app_state.get('moire_angle1', 0.0))
        self.moire_angle1_spin.setFixedWidth(100)
        self.moire_angle1_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.moire_angle1_spin.setSuffix('°')
        self.moire_angle1_spin.valueChanged.connect(lambda v: self.app_state.set('moire_angle1', v))
        moire_angle1_row.addWidget(self.moire_angle1_spin)
        self.moire_layout.addLayout(moire_angle1_row)

        moire_angle2_row = QHBoxLayout()
        moire_angle2_label = QLabel("Angle 2 (°):")
        moire_angle2_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        moire_angle2_row.addWidget(moire_angle2_label)
        moire_angle2_row.addStretch()
        self.moire_angle2_spin = QDoubleSpinBox()
        self.moire_angle2_spin.setRange(-180.0, 180.0)
        self.moire_angle2_spin.setDecimals(2)
        self.moire_angle2_spin.setSingleStep(0.5)
        self.moire_angle2_spin.setValue(self.app_state.get('moire_angle2', 5.0))
        self.moire_angle2_spin.setFixedWidth(100)
        self.moire_angle2_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.moire_angle2_spin.setSuffix('°')
        self.moire_angle2_spin.valueChanged.connect(lambda v: self.app_state.set('moire_angle2', v))
        moire_angle2_row.addWidget(self.moire_angle2_spin)
        self.moire_layout.addLayout(moire_angle2_row)

        moire_blend_row = QHBoxLayout()
        moire_blend_label = QLabel("Blend:")
        moire_blend_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        moire_blend_row.addWidget(moire_blend_label)
        moire_blend_row.addStretch()
        self.moire_blend_combo = QComboBox()
        self.moire_blend_combo.addItems(['Multiply', 'Add', 'Minimum', 'Maximum'])
        self.moire_blend_combo.setCurrentText(self.app_state.get('moire_blend_mode', 'Multiply'))
        self.moire_blend_combo.setFixedWidth(120)
        self.moire_blend_combo.currentTextChanged.connect(lambda t: self.app_state.set('moire_blend_mode', t))
        moire_blend_row.addWidget(self.moire_blend_combo)
        self.moire_layout.addLayout(moire_blend_row)

        hole_layout.addLayout(self.moire_layout)
        # Rotation angle
        rotation_layout = QHBoxLayout()
        self.rotation_label = QLabel("Rotation:")
        self.rotation_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        rotation_layout.addWidget(self.rotation_label)
        rotation_layout.addStretch()
        self.rotation_spin = QDoubleSpinBox()
        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setValue(self.app_state['rotation_angle'])
        self.rotation_spin.setSingleStep(1.0)
        self.rotation_spin.setDecimals(4)
        self.rotation_spin.setFixedWidth(100)
        self.rotation_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.rotation_spin.setSuffix('°')
        self.rotation_spin.valueChanged.connect(lambda v: self.app_state.set('rotation_angle', v))
        rotation_layout.addWidget(self.rotation_spin)
        hole_layout.addLayout(rotation_layout)

        # Update sides spin visibility based on shape
        self.update_shape_controls_visibility()
        self.shape_combo.currentTextChanged.connect(self.update_shape_controls_visibility)

        # Show/hide power exponent when mapping is Power Law
        def toggle_power_visibility():
            is_power = self.mapping_combo.currentText() == 'Power Law'
            self.power_spin.setVisible(is_power)
            power_label.setVisible(is_power)
        self.mapping_combo.currentTextChanged.connect(lambda _: toggle_power_visibility())
        toggle_power_visibility()

        control_layout.addWidget(hole_group)

        # Add stretch to push everything to top
        control_layout.addStretch()

        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setWidget(control_container)
        self.control_dock.setWidget(control_scroll)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.control_dock)

    def update_shape_controls_visibility(self):
        """Update visibility of shape-related controls based on selected shape type"""
        shape_type = self.shape_combo.currentText()
        is_polygon = shape_type == 'Polygon'

        # Show/hide sides controls for polygons
        self.sides_label.setVisible(is_polygon)
        self.sides_spin.setVisible(is_polygon)

        # Update the layout item visibility
        if hasattr(self, 'sides_layout'):
            for i in range(self.sides_layout.count()):
                item = self.sides_layout.itemAt(i)
                if item.widget():
                    item.widget().setVisible(is_polygon)

        # Also toggle Voronoi controls visibility based on grid type
        self.toggle_voronoi_controls()

    def on_grid_type_changed(self, grid_type: str):
        self.app_state.set('grid_type', grid_type)
        self.toggle_voronoi_controls()
        self.process_image()

    def toggle_voronoi_controls(self):
        is_voronoi = (self.grid_combo.currentText() == 'Voronoi')
        if hasattr(self, 'voronoi_layout'):
            for i in range(self.voronoi_layout.count()):
                item = self.voronoi_layout.itemAt(i)
                if item.layout():
                    for j in range(item.layout().count()):
                        w = item.layout().itemAt(j).widget()
                        if w:
                            w.setVisible(is_voronoi)

        # Toggle Polar controls visibility
        is_polar = (self.grid_combo.currentText() == 'Polar')
        if hasattr(self, 'polar_layout'):
            for i in range(self.polar_layout.count()):
                item = self.polar_layout.itemAt(i)
                if item.layout():
                    for j in range(item.layout().count()):
                        w = item.layout().itemAt(j).widget()
                        if w:
                            w.setVisible(is_polar)

        # Toggle Moiré controls visibility
        is_moire = (self.grid_combo.currentText() == 'Moiré')
        if hasattr(self, 'moire_layout'):
            for i in range(self.moire_layout.count()):
                item = self.moire_layout.itemAt(i)
                if item.layout():
                    for j in range(item.layout().count()):
                        w = item.layout().itemAt(j).widget()
                        if w:
                            w.setVisible(is_moire)

        # Toggle Grid Angle visibility - hide for Voronoi
        is_voronoi = (self.grid_combo.currentText() == 'Voronoi')
        if hasattr(self, 'grid_rotation_spin'):
            self.grid_rotation_spin.setVisible(not is_voronoi)
            # Also hide the label
            if hasattr(self, 'grid_rot_label'):
                self.grid_rot_label.setVisible(not is_voronoi)

        # Toggle Shape controls visibility - hide for Voronoi
        if hasattr(self, 'shape_label'):
            self.shape_label.setVisible(not is_voronoi)
        if hasattr(self, 'shape_combo'):
            self.shape_combo.setVisible(not is_voronoi)
        if hasattr(self, 'sides_layout'):
            for i in range(self.sides_layout.count()):
                item = self.sides_layout.itemAt(i)
                if item.widget():
                    item.widget().setVisible(not is_voronoi)
        if hasattr(self, 'rotation_label'):
            self.rotation_label.setVisible(not is_voronoi)
        if hasattr(self, 'rotation_spin'):
            self.rotation_spin.setVisible(not is_voronoi)

    def on_voronoi_min_scale_changed(self, value: float):
        # Clamp to <= max scale
        max_val = max(value, self.voronoi_max_scale_spin.value()) if hasattr(self, 'voronoi_max_scale_spin') else value
        if value > max_val:
            value = max_val
            self.voronoi_min_scale_spin.setValue(value)
        self.app_state.set('voronoi_min_scale', value)
        self.process_image()

    def on_voronoi_max_scale_changed(self, value: float):
        # Clamp to >= min scale
        min_val = min(value, self.voronoi_min_scale_spin.value()) if hasattr(self, 'voronoi_min_scale_spin') else value
        if value < min_val:
            value = min_val
            self.voronoi_max_scale_spin.setValue(value)
        self.app_state.set('voronoi_max_scale', value)
        self.process_image()

    def create_menu_bar(self):
        """Create the menu bar"""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu('File')

        open_action = QAction('Open Image', self)
        open_action.setShortcut('Ctrl+O')
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)

        save_project_action = QAction('Save Project', self)
        save_project_action.setShortcut('Ctrl+S')
        save_project_action.triggered.connect(self.save_project)
        file_menu.addAction(save_project_action)

        load_project_action = QAction('Load Project', self)
        load_project_action.setShortcut('Ctrl+L')
        load_project_action.triggered.connect(self.load_project)
        file_menu.addAction(load_project_action)

        file_menu.addSeparator()

        export_svg_action = QAction('Export SVG', self)
        export_svg_action.setShortcut('Ctrl+Shift+S')
        export_svg_action.triggered.connect(self.export_svg)
        file_menu.addAction(export_svg_action)

        export_png_action = QAction('Export PNG', self)
        export_png_action.setShortcut('Ctrl+P')
        export_png_action.triggered.connect(self.export_png)
        file_menu.addAction(export_png_action)

        export_dxf_action = QAction('Export DXF', self)
        export_dxf_action.setShortcut('Ctrl+D')
        export_dxf_action.triggered.connect(self.export_dxf)
        file_menu.addAction(export_dxf_action)

        file_menu.addSeparator()

        exit_action = QAction('Exit', self)
        exit_action.setShortcut('Ctrl+Q')
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Edit menu
        edit_menu = menubar.addMenu('Edit')

        reset_action = QAction('Reset to Defaults', self)
        reset_action.setShortcut('Ctrl+R')
        reset_action.triggered.connect(self.reset_to_defaults)
        edit_menu.addAction(reset_action)

        # View menu
        view_menu = menubar.addMenu('View')

        toggle_controls_action = QAction('Toggle Controls', self)
        toggle_controls_action.setShortcut('Ctrl+T')
        toggle_controls_action.triggered.connect(self.toggle_control_panel)
        view_menu.addAction(toggle_controls_action)

        toggle_logs_action = QAction('Toggle Logs', self)
        toggle_logs_action.setShortcut('Ctrl+G')
        toggle_logs_action.triggered.connect(self.toggle_logs)
        view_menu.addAction(toggle_logs_action)

        # Help menu
        help_menu = menubar.addMenu('Help')

        about_action = QAction('About', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

        docs_action = QAction('Open README', self)
        docs_action.triggered.connect(self.open_readme)
        help_menu.addAction(docs_action)

        diagnostics_action = QAction('Run Diagnostics', self)
        diagnostics_action.triggered.connect(self.run_diagnostics)
        help_menu.addAction(diagnostics_action)

        # Settings menu
        settings_menu = menubar.addMenu('Settings')
        theme_action = QAction('Theme && Preferences', self)
        theme_action.triggered.connect(self.open_settings_dialog)
        settings_menu.addAction(theme_action)

    def create_status_bar(self):
        """Create the status bar"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        # Progress bar for operations
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)

        # Prepare project actions (Save/Load)
        self.project_path = None

        # Add a simple log viewer dock
        self.log_dock = QDockWidget("Logs", self)
        self.log_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_dock.setWidget(self.log_view)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()

    def open_image(self):
        """Open an image file"""
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp);;All Files (*)"
        )

        if file_name:
            try:
                img = self._safe_open_image(file_name)
                self.app_state.current_image = img

                # Auto-detect panel size based on image aspect ratio
                self.auto_detect_panel_size()

                # Display the image
                self.display_image(self.app_state.current_image, self.original_image_label)

                # Process the image
                self.process_image()

                self.status_bar.showMessage(f"Loaded: {os.path.basename(file_name)}")
                # Track last opened image path for session persistence
                self._last_image_path = file_name
                self._analytics_event('open_image')
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load image: {str(e)}")
                self.progress_bar.setVisible(False)

    def _safe_open_image(self, path: str):
        """Open image with robust handling: EXIF orientation, mode conversion, downscale if huge."""
        try:
            from PIL import Image, ImageOps, ImageFile
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            img = Image.open(path)
            # Apply EXIF orientation
            try:
                img = ImageOps.exif_transpose(img)
            except Exception:
                pass
            # Convert unsupported modes to RGB
            if img.mode not in ("L", "RGB"):
                try:
                    img = img.convert('RGB')
                except Exception:
                    img = img.convert('L')
            # Downscale extremely large images to protect memory
            max_edge = 8000
            w, h = img.size
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                img = img.resize(new_size, Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS)
            return img
        except Exception as e:
            raise Exception(f"Unsupported or corrupted image file. Details: {e}")

    def auto_detect_panel_size(self):
        """Auto-detect panel size based on image aspect ratio"""
        if not self.app_state.current_image:
            return

        img_width, img_height = self.app_state.current_image.size
        aspect_ratio = img_width / img_height

        # Default shorter side to 48 inches
        if img_width < img_height:
            # Portrait orientation - width is shorter
            panel_width = 48.0
            panel_height = 48.0 / aspect_ratio
        elif img_width > img_height:
            # Landscape orientation - height is shorter
            panel_height = 48.0
            panel_width = 48.0 * aspect_ratio
        else:
            # Square image - both sides 48 inches
            panel_width = 48.0
            panel_height = 48.0

        # Update panel dimensions
        self.app_state.set('panel_width', panel_width)
        self.app_state.set('panel_height', panel_height)

        # Update UI spin boxes
        self.width_spin.setValue(panel_width)
        self.height_spin.setValue(panel_height)

    def display_image(self, pil_image, label, maintain_aspect=True):
        """Display a PIL image in a QLabel"""
        # Convert PIL to QPixmap
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')

        # Get image data
        img_data = pil_image.tobytes()
        bytes_per_line = pil_image.width * 3
        # Create QImage with explicit stride, then copy to own memory to avoid dangling buffers
        qimage = QImage(img_data, pil_image.width, pil_image.height, bytes_per_line, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage)

        # Store original pixmap for zoom functionality (only for final image)
        if label == self.final_image_label:
            self.original_pixmap = pixmap
            self.zoom_level = 1.0
            self.zoom_label.setText("100%")
            self.fit_to_window()

        # Scale based on aspect ratio lock setting and optimize for available space
        if label in [self.original_image_label, self.processed_image_label]:
            # For preview images, use larger scaling to fill available space better
            available_size = label.parentWidget().size() if label.parentWidget() else label.size()
            if maintain_aspect and self.app_state['aspect_ratio_locked']:
                scaled_pixmap = pixmap.scaled(available_size * 0.9, Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation)
            else:
                scaled_pixmap = pixmap.scaled(available_size * 0.9, Qt.AspectRatioMode.IgnoreAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation)
        else:
            # For other images (like final image), use normal scaling
            if maintain_aspect and self.app_state['aspect_ratio_locked']:
                scaled_pixmap = pixmap.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation)
            else:
                scaled_pixmap = pixmap.scaled(label.size(), Qt.AspectRatioMode.IgnoreAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation)
        label.setPixmap(scaled_pixmap)

        # Update label size to fit the image (but not for final image with zoom)
        if hasattr(label, 'setMinimumSize') and label != self.final_image_label:
            label.setMinimumSize(scaled_pixmap.size())

    def _get_user_data_dir(self, app_name: str = 'Holio') -> str:
        try:
            if sys.platform.startswith('win'):
                root = os.getenv('APPDATA') or os.path.expanduser('~\\AppData\\Roaming')
            elif sys.platform == 'darwin':
                root = os.path.expanduser('~/Library/Application Support')
            else:
                root = os.path.expanduser('~/.local/share')
            path = os.path.join(root, app_name)
            os.makedirs(path, exist_ok=True)
            return path
        except Exception:
            return os.path.abspath('.')

    def _session_config_path(self) -> str:
        return os.path.join(self._get_user_data_dir('Holio'), 'session.json')

    def _project_filter(self) -> str:
        return "Holio Project (*.holio.json);;JSON (*.json);;All Files (*)"

    def save_project(self):
        """Save current project (settings and optionally image path) to JSON."""
        project = {
            'state': self.app_state._data,
            'image_path': getattr(self, '_last_image_path', None),
            'version': '1.0'
        }
        try:
            default_name = 'project.holio.json'
            file_name, _ = QFileDialog.getSaveFileName(self, 'Save Project', default_name, self._project_filter())
            if not file_name:
                return
            import json
            with open(file_name, 'w', encoding='utf-8') as f:
                json.dump(project, f, indent=2)
            self.project_path = file_name
            self.status_bar.showMessage(f"Saved project: {os.path.basename(file_name)}")
            # Also store as last session
            with open(self._session_config_path(), 'w', encoding='utf-8') as f2:
                json.dump(project, f2, indent=2)
        except Exception as e:
            QMessageBox.critical(self, 'Save Project Error', f'Failed to save project: {str(e)}')

    def load_project(self):
        """Load project JSON and restore settings (and image if available)."""
        try:
            file_name, _ = QFileDialog.getOpenFileName(self, 'Load Project', '', self._project_filter())
            if not file_name:
                return
            self._load_project_from_path(file_name)
            self.project_path = file_name
            self.status_bar.showMessage(f"Loaded project: {os.path.basename(file_name)}")
        except Exception as e:
            QMessageBox.critical(self, 'Load Project Error', f'Failed to load project: {str(e)}')

    def _load_project_from_path(self, path: str):
        import json
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        state = data.get('state', {})
        for k, v in state.items():
            if k in self.app_state._data:
                self.app_state.set(k, v)
        # update UI controls to reflect state
        self.width_spin.setValue(self.app_state['panel_width'])
        self.height_spin.setValue(self.app_state['panel_height'])
        self.border_spin.setValue(self.app_state['border_distance'])
        self.min_d_spin.setValue(self.app_state['min_d'])
        self.max_d_spin.setValue(self.app_state['max_d'])
        self.min_gap_spin.setValue(self.app_state['min_gap'])
        self.mapping_combo.setCurrentText(self.app_state.get('mapping_type', 'Linear'))
        self.shape_combo.setCurrentText(self.app_state.get('shape_type', 'Circle'))
        self.sides_spin.setValue(self.app_state.get('num_sides', 6))
        self.rotation_spin.setValue(self.app_state.get('rotation_angle', 0.0))
        self.grid_combo.setCurrentText(self.app_state.get('grid_type', 'Square'))
        self.power_spin.setValue(self.app_state.get('power_exponent', 2.0))
        self.fill_slider.setValue(int(self.app_state.get('fill_percent', 100.0)))
        # attempt to load image
        img_path = data.get('image_path')
        if img_path and os.path.exists(img_path):
            from PIL import Image
            self.app_state.current_image = Image.open(img_path)
            self._last_image_path = img_path
            self.display_image(self.app_state.current_image, self.original_image_label)
            self.process_image()

    def load_last_session(self):
        """Load last session from per-user config if available."""
        try:
            path = self._session_config_path()
            if os.path.exists(path):
                self._load_project_from_path(path)
        except Exception:
            pass

    def process_image(self):
        """Process the current image with current settings"""
        if not self.app_state.current_image:
            return

        try:
            # Use a thread for processing to keep UI responsive
            self.run_processing_in_background()
        except Exception as e:
            QMessageBox.critical(self, "Processing Error", f"Failed to start processing: {str(e)}")

    class _ProcessWorker(QObject):
        finished = pyqtSignal(object)
        error = pyqtSignal(str)

        def __init__(self, processor, image, params):
            super().__init__()
            self.processor = processor
            self.image = image
            self.params = params

        def run(self):
            try:
                processed = self.processor.process_image(self.image, **self.params)
                self.finished.emit(processed)
            except Exception as e:
                self.error.emit(str(e))

    def run_processing_in_background(self):
        # Display original image in top-left (greyscale with filters)
        self.display_image(self.app_state.current_image, self.original_image_label)
        params = {key: self.app_state[key] for key in self.app_state._data.keys()}
        if hasattr(self, 'progress_bar') and self.progress_bar:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)  # busy
        self.status_bar.showMessage('Processing image...')

        self._thread = QThread(self)
        self._worker = self._ProcessWorker(self.image_processor, self.app_state.current_image, params)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_processing_finished)
        self._worker.error.connect(self._on_processing_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _on_processing_finished(self, processed):
        if hasattr(self, 'progress_bar') and self.progress_bar:
            self.progress_bar.setVisible(False)
        self.status_bar.showMessage('Processing complete')
        self.app_state.processed_image = processed
        self.display_image(processed, self.processed_image_label)
        self.generate_holes()

    def _on_processing_error(self, message: str):
        if hasattr(self, 'progress_bar') and self.progress_bar:
            self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "Processing Error", f"Failed to process image: {message}")

    def generate_holes(self):
        """Generate hole data from processed image"""
        if not self.app_state.processed_image:
            return

        try:
            # Calculate grid dimensions
            num_cols, num_rows, horizontal_spacing, vertical_spacing = self.calculate_grid_dimensions()

            # Validate hole constraints before generation
            if not self.validate_hole_constraints():
                return

            # Run hole generation in background as well
            self.run_generation_in_background(num_cols, num_rows, horizontal_spacing, vertical_spacing)

        except Exception as e:
            QMessageBox.critical(self, "Generation Error", f"Failed to start hole generation: {str(e)}")

    class _GenWorker(QObject):
        finished = pyqtSignal(object)
        error = pyqtSignal(str)

        def __init__(self, generator, args, kwargs):
            super().__init__()
            self.generator = generator
            self.args = args
            self.kwargs = kwargs

        def run(self):
            try:
                holes = self.generator.generate_holes_data(*self.args, **self.kwargs)
                self.finished.emit(holes)
            except Exception as e:
                self.error.emit(str(e))

    def run_generation_in_background(self, num_cols, num_rows, horizontal_spacing, vertical_spacing):
        if hasattr(self, 'progress_bar') and self.progress_bar:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
        self.status_bar.showMessage('Generating holes...')

        args = (
            self.app_state.processed_image, num_cols, num_rows,
            self.app_state['panel_width'], self.app_state['panel_height'],
            horizontal_spacing, vertical_spacing, self.app_state['grid_type'],
            self.app_state['min_d'], self.app_state['max_d'],
            self.app_state['mapping_type'], self.app_state['larger_for'] == 'Lighter areas',
            self.app_state['dark_percent'], self.app_state['light_percent'],
            self.app_state['threshold_grayscale'], self.app_state['border_distance'],
            self.app_state['include_partial'], self.app_state['shape_type'],
            self.app_state['num_sides'], self.app_state['rotation_angle'],
            self.app_state['num_rings'], self.app_state['angular_steps'],
            self.app_state['polar_center_x'], self.app_state['polar_center_y'],
            self.app_state['voronoi_seeds']
        )
        kwargs = dict(
            voronoi_min_scale=self.app_state['voronoi_min_scale'],
            voronoi_max_scale=self.app_state['voronoi_max_scale'],
            power_exponent=self.app_state['power_exponent'],
            cellsize=None,
            selected_custom_shape=self.app_state['selected_custom_shape'],
            min_gap=self.app_state['min_gap'],
            moire_frequency1=self.app_state.get('moire_frequency1'),
            moire_frequency2=self.app_state.get('moire_frequency2'),
            moire_angle1=self.app_state.get('moire_angle1'),
            moire_angle2=self.app_state.get('moire_angle2'),
            moire_blend_mode=self.app_state.get('moire_blend_mode'),
            grid_rotation_degrees=self.app_state.get('grid_rotation_degrees', 0.0)
        )

        self._gen_thread = QThread(self)
        self._gen_worker = self._GenWorker(self.hole_generator, args, kwargs)
        self._gen_worker.moveToThread(self._gen_thread)
        self._gen_thread.started.connect(self._gen_worker.run)
        self._gen_worker.finished.connect(self._on_generation_finished)
        self._gen_worker.error.connect(self._on_generation_error)
        self._gen_worker.finished.connect(self._gen_thread.quit)
        self._gen_worker.finished.connect(self._gen_worker.deleteLater)
        self._gen_thread.finished.connect(self._gen_thread.deleteLater)
        self._gen_thread.start()

    def _on_generation_finished(self, holes_data):
        if hasattr(self, 'progress_bar') and self.progress_bar:
            self.progress_bar.setVisible(False)
        self.app_state.holes_data = holes_data
        self.create_preview()
        self.status_bar.showMessage(f"Generated {len(holes_data)} holes")

    def _on_generation_error(self, message: str):
        if hasattr(self, 'progress_bar') and self.progress_bar:
            self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "Generation Error", f"Failed to generate holes: {message}")

    def calculate_grid_dimensions(self):
        """Calculate grid dimensions based on current settings"""
        physical_width = self.app_state['panel_width']
        physical_height = self.app_state['panel_height']
        grid_type = self.app_state['grid_type']
        cellsize = max(self.app_state['max_d'] + self.app_state['min_gap'], 0.1)

        if grid_type in ['Hexagonal', 'Triangular']:
            horizontal_spacing = cellsize
            vertical_spacing = cellsize * np.sqrt(3) / 2
        elif grid_type in ['Square', 'Isometric']:
            horizontal_spacing = cellsize
            vertical_spacing = cellsize
        elif grid_type == 'Polar':
            horizontal_spacing = vertical_spacing = cellsize
            num_cols = self.app_state['angular_steps']
            num_rows = self.app_state['num_rings']
            return num_cols, num_rows, horizontal_spacing, vertical_spacing
        elif grid_type == 'Voronoi':
            num_cols = num_rows = 1
            horizontal_spacing = vertical_spacing = 0
            return num_cols, num_rows, horizontal_spacing, vertical_spacing
        elif grid_type == 'Moiré':
            horizontal_spacing = vertical_spacing = cellsize
            num_cols = int(physical_width // horizontal_spacing) + 1
            num_rows = int(physical_height // vertical_spacing) + 1
            return num_cols, num_rows, horizontal_spacing, vertical_spacing
        else:
            horizontal_spacing = vertical_spacing = cellsize

        num_cols = int(physical_width // horizontal_spacing) + 1
        num_rows = int(physical_height // vertical_spacing) + 1
        return num_cols, num_rows, horizontal_spacing, vertical_spacing

    def create_preview(self):
        """Create a preview of the perforation pattern"""
        if not self.app_state.holes_data:
            return

        try:
            # Determine panel aspect ratio (inches)
            panel_w_in = self.app_state['panel_width']
            panel_h_in = self.app_state['panel_height']
            if panel_w_in <= 0 or panel_h_in <= 0:
                return
            panel_aspect = panel_w_in / panel_h_in

            # Use available pixel size from the scroll area; target a high-res preview
            available_size = self.final_image_scroll.size()
            avail_w = max(1, available_size.width())
            avail_h = max(1, available_size.height())

            # Target preview long edge for crispness (cap to 3000px)
            target_long_edge = min(max(avail_w, avail_h) * 2, 3000)
            if panel_aspect >= 1:
                display_width = int(target_long_edge)
                display_height = int(round(display_width / panel_aspect))
            else:
                display_height = int(target_long_edge)
                display_width = int(round(display_height * panel_aspect))

            # Create high-resolution image with supersampling for anti-aliasing
            png_img = self.exporters.create_png_export(
                self.app_state.holes_data,
                panel_w_in, panel_h_in,
                display_width, display_height,
                supersample_factor=2
            )

            self.display_image(png_img, self.final_image_label)

        except Exception as e:
            QMessageBox.warning(self, "Preview Error", f"Failed to create preview: {str(e)}")

    def export_svg(self):
        """Export as SVG"""
        if not self.app_state.holes_data:
            QMessageBox.warning(self, "Export Error", "No holes to export. Process an image first.")
            return

        file_name, _ = QFileDialog.getSaveFileName(
            self, "Export SVG", "perforation.svg", "SVG Files (*.svg)"
        )

        if file_name:
            try:
                svg_bytes = self.exporters.get_svg_bytes(
                    self.app_state.holes_data,
                    self.app_state['panel_width'], self.app_state['panel_height']
                )

                with open(file_name, 'wb') as f:
                    f.write(svg_bytes)

                self.status_bar.showMessage(f"Exported SVG: {os.path.basename(file_name)}")
                QMessageBox.information(self, "Export Complete", "SVG exported successfully!")
                self._analytics_event('export_svg')

            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to export SVG: {str(e)}")

    def export_png(self):
        """Export as PNG"""
        if not self.app_state.holes_data:
            QMessageBox.warning(self, "Export Error", "No holes to export. Process an image first.")
            return

        # Ask for preset
        presets = [
            ('Web (1920 long edge, AAx2)', 1920, 2),
            ('4K (3840 long edge, AAx3)', 3840, 3),
            ('8K (7680 long edge, AAx3)', 7680, 3),
            ('Custom...', -1, 2),
        ]
        items = [p[0] for p in presets]
        preset_item, ok = QInputDialog.getItem(self, 'PNG Preset', 'Choose preset', items, 1, False)
        if not ok:
            return
        chosen = presets[items.index(preset_item)]
        long_edge = chosen[1]
        supersample = chosen[2]
        if long_edge == -1:
            val, ok2 = QInputDialog.getInt(self, 'Custom long edge', 'Pixels', 3000, 64, 20000, 1)
            if not ok2:
                return
            long_edge = val
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Export PNG", "perforation.png", "PNG Files (*.png)"
        )

        if file_name:
            try:
                # Export at 4K long edge, preserving aspect, with strong anti-aliasing
                panel_w_in = self.app_state['panel_width']
                panel_h_in = self.app_state['panel_height']
                aspect = panel_w_in / panel_h_in if panel_h_in > 0 else 1.0
                if aspect >= 1:
                    width_px = long_edge
                    height_px = int(round(width_px / aspect))
                else:
                    height_px = long_edge
                    width_px = int(round(height_px * aspect))

                png_bytes = self.exporters.get_png_bytes(
                    self.app_state.holes_data,
                    panel_w_in, panel_h_in,
                    width_px, height_px,
                    supersample_factor=supersample
                )

                with open(file_name, 'wb') as f:
                    f.write(png_bytes)

                self.status_bar.showMessage(f"Exported PNG: {os.path.basename(file_name)}")
                QMessageBox.information(self, "Export Complete", "PNG exported successfully!")
                self._analytics_event('export_png')

            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to export PNG: {str(e)}")

    def export_dxf(self):
        """Export as DXF"""
        if not self.app_state.holes_data:
            QMessageBox.warning(self, "Export Error", "No holes to export. Process an image first.")
            return

        # Ask precision
        precision, okp = QInputDialog.getInt(self, 'DXF Precision', 'Decimal places', 4, 0, 8, 1)
        if not okp:
            return
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Export DXF", "perforation.dxf", "DXF Files (*.dxf)"
        )

        if file_name:
            try:
                dxf_bytes = self.exporters.get_dxf_bytes(
                    self.app_state.holes_data,
                    self.app_state['panel_width'], self.app_state['panel_height'],
                    precision=precision
                )

                with open(file_name, 'wb') as f:
                    f.write(dxf_bytes)

                self.status_bar.showMessage(f"Exported DXF: {os.path.basename(file_name)}")
                QMessageBox.information(self, "Export Complete", "DXF exported successfully!")
                self._analytics_event('export_dxf')

            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to export DXF: {str(e)}")

    # Event handlers
    def update_brightness(self, value):
        self.app_state.set('brightness', value / 100.0)
        self.process_image()

    def update_contrast(self, value):
        self.app_state.set('contrast', value / 100.0)
        self.process_image()

    def update_sharpness(self, value):
        self.app_state.set('sharpness', value / 100.0)
        self.process_image()

    def update_saturation(self, value):
        self.app_state.set('saturation', value / 100.0)
        self.process_image()

    def update_fill_percent(self, value):
        # Store on the generator for gating
        try:
            self.hole_generator.fill_percent_value = float(value)
        except Exception:
            self.hole_generator.fill_percent_value = 100.0
        self.generate_holes()

    def toggle_edge_detection(self):
        enabled = self.edge_detection_check.isChecked()
        self.app_state.set('apply_edge_detection', enabled)
        self.edge_type_combo.setVisible(enabled)
        self.edge_strength_slider.setVisible(enabled)
        self.process_image()

    def toggle_unsharp(self):
        enabled = self.unsharp_check.isChecked()
        self.app_state.set('apply_unsharp', enabled)
        # Show/hide unsharp parameter widgets
        parent_layout = self.unsharp_check.parentWidget().layout()
        # We already toggled individual widgets at creation; ensure visibility aligns now
        # (Handled below in a safer way)
        for idx in range(parent_layout.count()):
            pass
        # Explicitly control the params layout created above
        # Find and toggle direct children we created
        self.unsharp_radius_spin.setVisible(enabled)
        self.unsharp_percent_spin.setVisible(enabled)
        self.unsharp_threshold_spin.setVisible(enabled)
        self.process_image()

    def toggle_emboss(self):
        enabled = self.emboss_check.isChecked()
        self.app_state.set('apply_emboss', enabled)
        self.emboss_strength_spin.setVisible(enabled)
        self.emboss_dir_combo.setVisible(enabled)
        self.process_image()

    def toggle_noise_reduction(self):
        enabled = self.noise_check.isChecked()
        self.app_state.set('apply_noise_reduction', enabled)
        self.noise_type_combo.setVisible(enabled)
        self.noise_strength_slider.setVisible(enabled)
        self.process_image()

    def on_units_changed(self, units):
        """Handle units change between Inches and mm"""
        self.app_state.set('units', units)
        # Update suffixes and values to reflect selected units
        if units == 'mm':
            self.width_spin.setSuffix('mm')
            self.height_spin.setSuffix('mm')
            self.border_spin.setSuffix('mm')
            self.min_d_spin.setSuffix('mm')
            self.max_d_spin.setSuffix('mm')
            self.min_gap_spin.setSuffix('mm')
        else:
            self.width_spin.setSuffix('"')
            self.height_spin.setSuffix('"')
            self.border_spin.setSuffix('"')
            self.min_d_spin.setSuffix('"')
            self.max_d_spin.setSuffix('"')
            self.min_gap_spin.setSuffix('"')

        # Refresh displayed values using conversion helpers
        self.width_spin.setValue(self._get_distance('panel_width'))
        self.height_spin.setValue(self._get_distance('panel_height'))
        self.border_spin.setValue(self._get_distance('border_distance'))
        self.min_d_spin.setValue(self._get_distance('min_d'))
        self.max_d_spin.setValue(self._get_distance('max_d'))
        self.min_gap_spin.setValue(self._get_distance('min_gap'))

    def toggle_aspect_lock(self):
        """Toggle aspect ratio lock"""
        locked = self.aspect_lock_button.isChecked()
        self.app_state.set('aspect_ratio_locked', locked)
        self.aspect_lock_button.setText("Lock Aspect" if locked else "Unlock Aspect")

        # Re-display images with new aspect ratio setting
        if self.app_state.current_image:
            self.display_image(self.app_state.current_image, self.original_image_label)
        if self.app_state.processed_image:
            self.display_image(self.app_state.processed_image, self.processed_image_label)
        if self.app_state.holes_data:
            # Recreate the final image with new aspect ratio
            self.create_preview()

    # Unit conversion helpers
    def _is_mm(self) -> bool:
        return self.app_state.get('units', 'Inches') == 'mm'

    def _to_display_units(self, inches_value: float) -> float:
        return inches_value * 25.4 if self._is_mm() else inches_value

    def _from_display_units(self, display_value: float) -> float:
        return display_value / 25.4 if self._is_mm() else display_value

    def _get_distance(self, key: str) -> float:
        return self._to_display_units(float(self.app_state.get(key, 0.0)))

    def _set_distance(self, key: str, display_value: float):
        self.app_state.set(key, float(self._from_display_units(display_value)))

    def on_state_changed(self):
        """Handle state changes"""
        # Regenerate holes when settings change
        self.validate_and_clamp_state()
        if self.app_state.current_image and self.app_state.processed_image:
            self.generate_holes()

    def reset_to_defaults(self):
        """Reset all settings to defaults"""
        # Reset all app state values
        for key, value in self.image_processor.defaults.items():
            if key in self.app_state._data:
                self.app_state.set(key, value)

        # Update UI elements
        self.width_spin.setValue(self.app_state['panel_width'])
        self.height_spin.setValue(self.app_state['panel_height'])
        self.border_spin.setValue(self.app_state['border_distance'])
        self.units_combo.setCurrentText(self.app_state['units'])
        self.brightness_slider.setValue(int(self.app_state['brightness'] * 100))
        self.contrast_slider.setValue(int(self.app_state['contrast'] * 100))
        self.sharpness_slider.setValue(int(self.app_state['sharpness'] * 100))
        self.saturation_slider.setValue(int(self.app_state['saturation'] * 100))
        self.equalize_check.setChecked(self.app_state['apply_equalize'])
        self.edge_detection_check.setChecked(self.app_state['apply_edge_detection'])
        self.grid_combo.setCurrentText(self.app_state['grid_type'])
        self.min_d_spin.setValue(self.app_state['min_d'])
        self.max_d_spin.setValue(self.app_state['max_d'])
        self.min_gap_spin.setValue(self.app_state['min_gap'])
        self.shape_combo.setCurrentText(self.app_state['shape_type'])
        self.sides_spin.setValue(self.app_state['num_sides'])
        self.rotation_spin.setValue(self.app_state['rotation_angle'])
        self.aspect_lock_button.setChecked(self.app_state['aspect_ratio_locked'])

        # Reprocess if we have an image
        if self.app_state.current_image:
            self.process_image()

        self.status_bar.showMessage("Reset to defaults")

    def toggle_control_panel(self):
        """Toggle the control panel visibility"""
        self.control_dock.setVisible(not self.control_dock.isVisible())

    def toggle_logs(self):
        """Toggle the logs dock visibility and refresh content"""
        if self.log_dock.isVisible():
            self.log_dock.hide()
            return
        # Load log file from main's user data dir
        try:
            if sys.platform.startswith('win'):
                root = os.getenv('APPDATA') or os.path.expanduser('~\\AppData\\Roaming')
            elif sys.platform == 'darwin':
                root = os.path.expanduser('~/Library/Application Support')
            else:
                root = os.path.expanduser('~/.local/share')
            log_path = os.path.join(root, 'Holio', 'holio.log')
            if os.path.exists(log_path):
                with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                self.log_view.setPlainText(content)
            else:
                self.log_view.setPlainText('No log file found yet.')
        except Exception as e:
            self.log_view.setPlainText(f'Error loading logs: {e}')
        self.log_dock.show()

    def show_about(self):
        """Show about dialog"""
        QMessageBox.about(
            self, "About Holio",
            "Holio converts images into perforation patterns for manufacturing.\n\n"
            "Key features:\n"
            "- Image adjustments and filters (edge detection, emboss, noise reduction).\n"
            "- Grid strategies: Square, Hexagonal, Polar, Voronoi, Moiré.\n"
            "- Exports: SVG, PNG (supersampled), DXF (R2018, layers, precision).\n\n"
            "Version 1.0\n"
            "Built with PyQt6"
        )

    def open_readme(self):
        """Open README in default browser or viewer"""
        try:
            base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
        except Exception:
            base_path = os.path.abspath('.')
        readme_path = os.path.abspath(os.path.join(base_path, 'README.md'))
        if os.path.exists(readme_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(readme_path))
        else:
            # fallback: show message
            QMessageBox.information(self, 'README', 'README.md not found next to the executable.')

    def closeEvent(self, event):
        """Handle application close"""
        event.accept()

    def apply_theme(self, theme: str):
        if theme == 'Dark':
            self.setStyleSheet("""
                QMainWindow { background: #222; color: #eee; }
                QLabel, QCheckBox, QComboBox, QSpinBox, QDoubleSpinBox, QPushButton { color: #eee; }
                QGroupBox { border: 1px solid #444; margin-top: 6px; }
                QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }
            """)
        else:
            self.setStyleSheet("")
        self.app_state.set('theme', theme)

    def open_settings_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle('Settings')
        form = QFormLayout(dlg)

        theme_combo = QComboBox(dlg)
        theme_combo.addItems(['Light', 'Dark'])
        theme_combo.setCurrentText(self.app_state.get('theme', 'Light'))

        analytics_check = QCheckBox('Enable anonymous analytics (opt-in)')
        analytics_check.setChecked(bool(self.app_state.get('analytics_enabled', False)))

        form.addRow('Theme', theme_combo)
        form.addRow('', analytics_check)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        form.addRow(buttons)

        def accept():
            self.apply_theme(theme_combo.currentText())
            self.app_state.set('analytics_enabled', analytics_check.isChecked())
            dlg.accept()

        buttons.accepted.connect(accept)
        buttons.rejected.connect(dlg.reject)
        dlg.exec()

    def run_diagnostics(self):
        """Quick internal QA: generate a tiny set for each grid/mapping and report counts."""
        if not self.app_state.current_image:
            QMessageBox.information(self, 'Diagnostics', 'Load an image first to run diagnostics.')
            return
        try:
            base_grid = ['Square', 'Hexagonal', 'Polar', 'Voronoi', 'Moiré']
            mappings = ['Linear', 'Quadratic', 'Cubic', 'Square Root', 'Exponential', 'Logarithmic', 'Power Law']
            results = []
            # Use a smaller panel for speed
            pw, ph = 10.0, 10.0
            for grid in base_grid:
                for mapping in mappings[:3]:  # sample subset for speed
                    num_cols, num_rows, hs, vs = self.calculate_grid_dimensions()
                    num_cols = max(5, min(15, num_cols))
                    num_rows = max(5, min(15, num_rows))
                    holes = self.hole_generator.generate_holes_data(
                        self.app_state.processed_image or self.app_state.current_image.convert('L'),
                        num_cols, num_rows,
                        pw, ph,
                        hs or 0.2, vs or 0.2, grid,
                        0.1, 0.5,
                        mapping, False,
                        0.0, 0.0,
                        0, 0.25,
                        False, 'Circle',
                        6, 0.0,
                        10, 24,
                        0.5, 0.5,
                        200,
                        0.3, 0.8,
                        2.0, None,
                        None,
                        0.08,
                        50, 52,
                        0.0, 5.0,
                        'Multiply',
                        0.0
                    )
                    results.append(f"{grid}/{mapping}: {len(holes)} holes")
            QMessageBox.information(self, 'Diagnostics', "\n".join(results[:20]))
        except Exception as e:
            QMessageBox.warning(self, 'Diagnostics', f'Failed: {e}')

    def _analytics_event(self, name: str):
        """Very simple analytics stub: writes events to log if enabled."""
        try:
            if not bool(self.app_state.get('analytics_enabled', False)):
                return
            import logging
            logging.info(f"analytics_event:{name}")
        except Exception:
            pass
