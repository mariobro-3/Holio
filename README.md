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

### Pattern Generation & Solver Engine
- **Square Grid**: Regular orthogonal pattern with symmetric panel centering
- **Hexagonal Grid**: Efficient honeycomb arrangement
- **Polar Grid**: Circular radial pattern with exact chord spacing and customizable center
- **Voronoi Grid**: Bounded mirrored-wall cellular tessellation with density-weighted Lloyd CVT relaxation and edge-inradius clearance
- **Moire Grid**: Analytical interference patterns with adjustable frequencies and isotropic scaling
- **Adaptive Stipple**: Importance-sampled blue-noise distribution with Lloyd/force relaxation
- Polar rings/holes per ring and Voronoi/Stipple seed counts default to **Auto**, which spaces them by the hole pitch so every grid type produces a picture with comparable density

Additional pattern & solver controls:
- Solver modes: **Area-Preserving** (hole area follows tone, \(A \propto d^2\)), **Standard** (hole diameter follows tone), **Relaxed (Lloyd/Force)** (relaxes Voronoi and Stipple seeds; regular grids are already evenly spaced), and **Error-Diffused** (serpentine Floyd-Steinberg & hexagonal halftone diffusion on Square and Hexagonal grids; other grids fall back to Area-Preserving and say so)
- Anti-aliased **Area Average**, **Bilinear**, and **Point** image sampling
- Global **KD-tree minimum-gap constraint solver** (`Shrink`, `Relax`, or `Prune`) guaranteeing zero hole overlaps
- Optional **discrete CNC tooling / punch die sizes**
- Real-time manufacturing metrics (hole count, open area %, minimum achieved gap, cut perimeter length, solve time)
- Grid rotation at any angle around the panel center
- Power-law and other intensity mapping functions
- Configurable minimum and maximum hole diameter, dark/light percentile clipping, and a grayscale threshold that leaves the faintest areas (the ones that would get the smallest holes) solid
- Border distance control and optional partial edge holes
- Custom SVG hole shapes (circle, polygon, safely sanitized SVG paths)

### Security & Hardening
- Decompression-bomb pixel and file-size bounds on image loading plus format allowlisting
- XXE/DTD/script-safe SVG custom shape parsing via `defusedxml` and strict path `d` sanitization
- Strict RFC 8259 JSON project validation (rejects `NaN`/`Infinity`, excessive depth, unknown/out-of-range values, and UNC/network paths)
- Atomic file writes (`os.replace`) for projects and exports, plus owner-only user data directories and CRLF-sanitized logging
- Memory and candidate caps across the pattern solver and PNG rasterizer

### Export Formats
- **SVG**: Vector graphics with precise dimensions
- **PNG**: High-resolution raster with exact anti-aliased hole coverage (the preview and PNG match the cut geometry's open area)
- **DXF**: CAD format (R2018) with organized layers for CNC manufacturing

### User Interface
- Dark theme by default (switch with the toolbar's Light/Dark mode button; your choice is remembered)
- Drag and drop an image onto the window to open it
- Live metric chips above the pattern (holes, open area, minimum gap, overlaps, cut length)
- Dockable control panel with collapsible sections, aligned fields, and live slider values
- Mouse wheel scrolls the control panel instead of changing values you did not click; typed values apply on Enter
- Panel aspect-ratio lock so the image is never stretched onto the panel
- Collapsible preview sections that resize with the window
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

1. **Open Image**: File → Open Image (Ctrl+O), or drag an image onto the window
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
Holio/
├── main.py                 # Application entry point
├── build_exe.py            # Cross-platform PyInstaller build script
├── requirements.txt        # Python dependencies
├── icon.ico                # Application icon
├── core/                   # Core processing modules (UI-independent)
│   ├── security.py         # Validation, safe I/O, SVG/JSON hardening, resource limits
│   ├── image_processor.py  # Image enhancement and filters
│   ├── pattern_solver.py   # Vectorized pattern solver engine & KD-tree constraint solver
│   ├── hole_generator.py   # Backwards-compatible pattern generation facade
│   └── exporters.py        # SVG/PNG/DXF export
├── ui/                     # User interface
│   └── main_window.py      # Main application window
└── tests/                  # Automated unit, security, solver, exporter, and headless UI tests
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
- **Theme**: Choose between Light and Dark themes (Dark is the default; the choice persists between launches)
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
- **SciPy**: Scientific computing (Voronoi, cKDTree, ndimage filters)
- **svgwrite**: SVG generation
- **ezdxf**: DXF file creation
- **defusedxml**: Hardened XML/SVG parsing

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
