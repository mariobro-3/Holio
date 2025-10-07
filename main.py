"""
Holio - PyQt6 Main Entry Point
"""
import sys
import os
import faulthandler
import traceback
import logging
from logging.handlers import RotatingFileHandler
from PyQt6.QtWidgets import QApplication, QSplashScreen
from PyQt6.QtCore import Qt, qInstallMessageHandler, QtMsgType
from PyQt6.QtGui import QIcon, QPixmap
from ui.main_window import HolioMainWindow


def _get_base_path():
    """Return base path for bundled resources (PyInstaller aware)."""
    try:
        return getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    except Exception:
        return os.path.abspath('.')


def _get_user_data_dir(app_name: str = 'Holio') -> str:
    """Return a writable per-user application data directory and ensure it exists."""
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

def main():
    """Main application entry point"""
    # Enable crash diagnostics
    try:
        faulthandler.enable()
    except Exception:
        pass

    # Configure logging to per-user data directory
    user_data_dir = _get_user_data_dir('Holio')
    log_file = os.path.join(user_data_dir, 'holio.log')
    # Setup rotating file handler
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    # Clear default handlers
    logger.handlers = []
    try:
        fh = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3, encoding='utf-8')
        fh.setFormatter(formatter)
        fh.setLevel(logging.DEBUG)
        logger.addHandler(fh)
    except Exception:
        logging.basicConfig(level=logging.DEBUG, format='%(asctime)s [%(levelname)s] %(message)s')

    def excepthook(exc_type, exc, tb):
        msg = ''.join(traceback.format_exception(exc_type, exc, tb))
        logging.error('Uncaught exception:\n%s', msg)
        print(msg, file=sys.stderr)
        # Don't swallow; re-raise default behavior
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = excepthook

    def qt_message_handler(mode, context, message):
        level = {
            QtMsgType.QtDebugMsg: logging.DEBUG,
            QtMsgType.QtInfoMsg: logging.INFO,
            QtMsgType.QtWarningMsg: logging.WARNING,
            QtMsgType.QtCriticalMsg: logging.ERROR,
            QtMsgType.QtFatalMsg: logging.CRITICAL,
        }.get(mode, logging.INFO)
        logging.log(level, 'Qt: %s', message)

    try:
        qInstallMessageHandler(qt_message_handler)
    except Exception:
        pass
    # Enable high DPI scaling
    try:
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        # Try different attribute names for high DPI scaling
        try:
            QApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling, True)
        except AttributeError:
            try:
                QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
            except AttributeError:
                pass  # Skip if not available
    except AttributeError:
        pass  # Skip high DPI setup if not available

    app = QApplication(sys.argv)
    app.setApplicationName("Holio")
    app.setApplicationVersion("1.0")
    app.setOrganizationName("Holio")

    # Set application icon for taskbar/dock (PyInstaller-aware)
    base_path = _get_base_path()
    icon_path = os.path.join(base_path, 'icon.ico')
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    # Create and show main window
    # Optional splash screen during startup
    try:
        splash_pix = QPixmap(600, 300)
        splash_pix.fill(Qt.GlobalColor.black)
        splash = QSplashScreen(splash_pix)
        splash.showMessage('  Loading Holio...', Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, Qt.GlobalColor.white)
        splash.show()
        app.processEvents()
    except Exception:
        splash = None

    window = HolioMainWindow()
    if splash:
        splash.finish(window)
    window.show()

    # Start event loop
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
