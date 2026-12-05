"""
Build script for creating Holio executable with PyInstaller.
Cross-platform separator safe (Windows/Linux/macOS).
"""
import os
import PyInstaller.__main__


def _add_data_arg(src: str, dst: str) -> str:
    return f"--add-data={src}{os.pathsep}{dst}"


def build_exe() -> None:
    """Build the PyQt6 application into a standalone executable."""
    options = [
        "main.py",
        "--onefile",
        "--windowed",
        "--name=Holio",
        "--icon=icon.ico",
        "--workpath=.pyibuild",
        "--distpath=dist",
        "--hidden-import=PyQt6.QtCore",
        "--hidden-import=PyQt6.QtGui",
        "--hidden-import=PyQt6.QtWidgets",
        "--hidden-import=PIL",
        "--hidden-import=numpy",
        "--hidden-import=scipy",
        "--hidden-import=scipy.ndimage",
        "--hidden-import=scipy.spatial",
        "--hidden-import=svgwrite",
        "--hidden-import=ezdxf",
        "--hidden-import=defusedxml",
        "--hidden-import=defusedxml.ElementTree",
        "--hidden-import=core.security",
        "--hidden-import=core.image_processor",
        "--hidden-import=core.pattern_solver",
        "--hidden-import=core.hole_generator",
        "--hidden-import=core.exporters",
        "--clean",
        "--noconfirm",
    ]

    if not os.path.exists("icon.ico"):
        options.remove("--icon=icon.ico")
    else:
        options.append(_add_data_arg("icon.ico", "."))

    if os.path.exists("README.md"):
        options.append(_add_data_arg("README.md", "."))
    if os.path.exists("defaults.json"):
        options.append(_add_data_arg("defaults.json", "."))
    if os.path.exists("resources"):
        options.append(_add_data_arg("resources", "resources"))

    print("Building Holio executable...")
    print("This may take a few minutes...")

    PyInstaller.__main__.run(options)

    print("\nBuild complete!")
    print("Executable created in 'dist' folder")


if __name__ == "__main__":
    build_exe()
