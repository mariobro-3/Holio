"""
Build script for creating Holio executable with PyInstaller
"""
import PyInstaller.__main__
import os

def build_exe():
    """Build the PyQt6 application into an executable"""

    # PyInstaller options
    options = [
        'main.py',  # Main script
        '--onefile',  # Create single executable
        '--windowed',  # No console window
        '--name=Holio',  # Executable name
        '--icon=icon.ico',  # Application icon (if exists)
        '--workpath=.pyibuild',  # Use alternate work path to avoid OneDrive locks
        '--distpath=dist',  # Output dist folder
        '--hidden-import=PyQt6.QtCore',
        '--hidden-import=PyQt6.QtGui',
        '--hidden-import=PyQt6.QtWidgets',
        '--hidden-import=PIL',
        '--hidden-import=numpy',
        '--hidden-import=scipy',
        '--hidden-import=svgwrite',
        '--hidden-import=ezdxf',
        '--hidden-import=xml.etree.ElementTree',
        '--clean',  # Clean cache
        '--noconfirm',  # Don't ask for confirmation
    ]

    # Add icon if it exists (runtime + exe icon)
    if not os.path.exists('icon.ico'):
        # Remove icon option if no icon file exists
        options.remove('--icon=icon.ico')
    else:
        options.append('--add-data=icon.ico;.')

    # Bundle optional files commonly needed at runtime
    if os.path.exists('README.md'):
        options.append('--add-data=README.md;.')
    if os.path.exists('defaults.json'):
        options.append('--add-data=defaults.json;.')
    # Bundle resources folder if present
    if os.path.exists('resources'):
        options.append('--add-data=resources;resources')

    print("Building Holio executable...")
    print("This may take a few minutes...")

    PyInstaller.__main__.run(options)

    print("\nBuild complete!")
    print("Executable created in 'dist' folder")
    print("You can now distribute 'dist/Holio.exe'")

if __name__ == "__main__":
    build_exe()
