# Holio

Holio is a desktop application for converting images into perforation patterns suitable for manufacturing. Built with PyQt6, it provides a comprehensive set of tools for image processing, pattern generation, and export to industry-standard formats.

## Overview

Holio transforms grayscale image intensity into hole sizes and positions, offering real-time preview and multiple grid strategies. The application is designed with a modular architecture that separates image processing, pattern generation, and export functionality for clarity and maintainability.

## Key Features

### Image Processing
- Adjustable brightness, contrast, sharpness, and saturation
- Gamma correction and histogram equalization
- Unsharp mask for enhanced detail
- Edge detection filters (Sobel, Laplacian, Canny)
- Emboss effects with directional control
- Noise reduction (median and bilateral filtering)
- Gaussian blur

### Pattern Generation
- **Square Grid**: Regular orthogonal pattern
- **Hexagonal Grid**: Efficient honeycomb arrangement
- **Polar Grid**: Circular radial pattern with customizable center
- **Voronoi Grid**: Organic cellular structure
- **Moire Grid**: Interference patterns with adjustable frequencies

Additional pattern controls:
- Grid rotation at any angle
- Power-law and other intensity mapping functions
- Configurable minimum and maximum hole diameter
- Minimum gap enforcement between holes
- Border distance control
- Optional partial hole inclusion at edges
- Custom hole shapes (circle, polygon, custom paths)

### Export Formats
- **SVG**: Vector graphics with precise dimensions
- **PNG**: High-resolution raster with anti-aliasing
- **DXF**: CAD format (R2018) with organized layers for CNC manufacturing

### User Interface
- Dockable control panels
- Collapsible preview sections
- Fullscreen viewer with zoom and pan
- Comprehensive keyboard shortcuts
- Log viewer for debugging
- Settings dialog with theme selection
- Context-sensitive tooltips

### Performance
- Threaded processing to maintain UI responsiveness
- Automatic downscaling of oversized images
- Supersampled previews for accurate representation
- Efficient memory management with garbage collection

## Installation

### Requirements
- Python 3.11 or higher
- Windows 10/11 (primary target platform)

### From Source

1. Clone the repository:
```bash
git clone https://github.com/mariobro-3/Holio.git
cd newHolioExe
```

2. Create and activate a virtual environment:
```bash
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Windows Command Prompt
venv\Scripts\activate.bat
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
python main.py
```

### Building Executable

To create a standalone Windows executable:

```bash
python build_exe.py
```

The executable will be created in the `dist` folder as `Holio.exe`. This single-file executable includes all dependencies and can be distributed without requiring Python installation.

## Usage

### Basic Workflow

1. **Open Image**: File → Open Image (Ctrl+O)
2. **Adjust Processing**: Use the Controls panel to modify image processing parameters
3. **Configure Pattern**: Select grid type and adjust hole size, spacing, and other parameters
4. **Preview**: View the result in the Preview panel; use zoom and fullscreen for detailed inspection
5. **Export**: File → Export SVG/PNG/DXF

### Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| Ctrl+O | Open image |
| Ctrl+S | Save project |
| Ctrl+L | Load project |
| Ctrl+R | Reset to defaults |
| Ctrl+T | Toggle controls panel |
| Ctrl+Q | Quit application |
| Ctrl+Shift+S | Export SVG |
| Ctrl+P | Export PNG |
| Ctrl+D | Export DXF |
| Ctrl+G | Toggle logs dock |

### Grid Types

**Square Grid**: Traditional orthogonal arrangement. Best for uniform coverage and simple manufacturing.

**Hexagonal Grid**: Offset rows create hexagonal cells. Provides better packing efficiency than square grids.

**Polar Grid**: Concentric circles with radial symmetry. Ideal for circular designs or patterns that radiate from a center point.

**Voronoi Grid**: Organic pattern based on Voronoi tessellation. Creates natural-looking, irregular spacing.

**Moire Grid**: Interference pattern created by overlaying two periodic patterns at different frequencies and angles.

### Intensity Mapping

Control how image brightness maps to hole size:

- **Linear**: Direct 1:1 mapping
- **Quadratic**: Emphasizes darker regions
- **Cubic**: Strong emphasis on darker regions
- **Square Root**: Emphasizes lighter regions
- **Exponential**: Dramatic contrast enhancement
- **Logarithmic**: Compresses dynamic range
- **Power Law**: Customizable exponent for fine control

### Export Options

**SVG Export**: Vector format suitable for laser cutting, vinyl cutting, or further editing in vector graphics software. Preserves exact dimensions and shapes.

**PNG Export**: High-resolution raster image with configurable dimensions and supersampling for smooth edges. Suitable for visualization and documentation.

**DXF Export**: CAD format compatible with CNC machines, laser cutters, and professional CAD software. Includes separate layers for panel outline and holes. Configurable numeric precision.

## Project Structure

```
newHolioExe/
├── main.py                 # Application entry point
├── build_exe.py           # PyInstaller build script
├── requirements.txt       # Python dependencies
├── icon.ico              # Application icon
├── core/                 # Core processing modules
│   ├── image_processor.py    # Image enhancement and filters
│   ├── hole_generator.py     # Pattern generation algorithms
│   └── exporters.py          # SVG/PNG/DXF export
└── ui/                   # User interface
    └── main_window.py        # Main application window
```

## Project Settings

### Save/Load Projects

Projects store all current settings and the last image path in JSON format. This allows you to:
- Save your current configuration for later use
- Share settings with colleagues
- Maintain consistency across multiple exports

Use File → Save Project (Ctrl+S) and File → Load Project (Ctrl+L).

### Application Settings

Access via Edit → Settings:
- **Theme**: Choose between Light and Dark themes
- **Analytics**: Opt-in to anonymous usage logging (local only)

Settings are persisted between sessions.

## Logging and Diagnostics

Logs are written to `%APPDATA%\Holio\holio.log` with automatic rotation (3 backups, 2MB each).

View current log: View → Toggle Logs (Ctrl+G)

Run diagnostics: Help → Run Diagnostics (performs sanity checks on grid generation and mapping functions)

## Privacy

When analytics are enabled in Settings, anonymous usage events are logged locally. No personal information or image data is collected or transmitted. All logging is strictly local to your machine.

## Troubleshooting

**Slow performance with large images**: Holio automatically downscales images exceeding memory limits. For best performance, use images under 4000x4000 pixels.

**Distorted exports**: Verify that panel dimensions, units, and minimum gap settings are appropriate for your material and manufacturing process.

**DXF compatibility issues**: Holio exports DXF R2018 format. If your CAD software requires a different version, use the precision setting to control numeric accuracy or convert using a DXF translator.

**Missing holes at edges**: Enable "Include Partial Holes" or reduce border distance in pattern settings.

**Application won't start**: Check `%APPDATA%\Holio\holio.log` for error messages. Ensure all dependencies are installed correctly.

## Technical Details

### Dependencies

- **PyQt6**: Cross-platform GUI framework
- **Pillow**: Image processing library
- **NumPy**: Numerical computing
- **SciPy**: Scientific computing (Voronoi, ndimage filters)
- **svgwrite**: SVG generation
- **ezdxf**: DXF file creation
- **scikit-image**: Advanced image processing
- **opencv-python**: Computer vision algorithms

### Architecture

Holio follows a modular architecture with clear separation of concerns:

- **Core modules**: Pure Python logic without UI dependencies, enabling headless operation or integration into other applications
- **UI modules**: PyQt6-based interface that consumes core functionality
- **Threaded processing**: All compute-intensive operations run in background threads to maintain UI responsiveness

### Memory Management

- Images are automatically downscaled if they exceed practical processing limits
- Garbage collection is triggered after major processing operations
- Preview images use reduced resolution to minimize memory footprint

## Contributing

Contributions are welcome. Please ensure:
- Code follows existing style and structure
- Core modules remain UI-independent
- New features include appropriate error handling and logging
- Complex algorithms are documented with comments

## License

License information not yet specified. All rights reserved by the author unless stated otherwise.

## Support

For issues, questions, or feature requests, please check the logs first (`%APPDATA%\Holio\holio.log`), then run diagnostics (Help → Run Diagnostics). Include relevant log excerpts when reporting issues.

## Acknowledgments

Built with Python and PyQt6. Uses industry-standard libraries for image processing, scientific computing, and file format support.

Created by Cole Studer @mariobro_3 on X
mariobrodev3@gmail.com
