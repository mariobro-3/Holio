"""
Holio - PyQt6 Main Entry Point
"""
import faulthandler
import logging
import os
import sys
import traceback
from logging.handlers import RotatingFileHandler

from PyQt6.QtCore import Qt, QtMsgType, qInstallMessageHandler
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import QApplication, QSplashScreen

from core.security import get_user_data_dir, sanitize_log_text
from ui.main_window import HolioMainWindow


class _SanitizingLogFilter(logging.Filter):
    """Prevent CRLF / control-character log injection in formatted log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str) and not record.args:
            record.msg = sanitize_log_text(record.msg, max_len=4096)
        return True


def _get_base_path() -> str:
    """Return base path for bundled resources (PyInstaller aware)."""
    try:
        return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    except Exception:
        return os.path.abspath(".")


def _get_user_data_dir(app_name: str = "Holio") -> str:
    """Return a secure per-user application data directory and ensure it exists."""
    return get_user_data_dir(app_name)


def main() -> None:
    """Main application entry point."""
    # Enable crash diagnostics only when stderr is a valid stream (PyInstaller --windowed sets it to None)
    try:
        if sys.stderr is not None and hasattr(sys.stderr, "fileno"):
            faulthandler.enable()
    except Exception:
        pass

    # Configure rotating logging in secure per-user data directory
    user_data_dir = _get_user_data_dir("Holio")
    log_file = os.path.join(user_data_dir, "holio.log")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    logger.handlers = []
    try:
        fh = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        if os.name == "posix" and os.path.exists(log_file):
            try:
                os.chmod(log_file, 0o600)
            except OSError:
                pass
        fh.setFormatter(formatter)
        fh.setLevel(logging.INFO)
        fh.addFilter(_SanitizingLogFilter())
        logger.addHandler(fh)
    except Exception:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
        )

    def excepthook(exc_type, exc, tb):
        msg = "".join(traceback.format_exception(exc_type, exc, tb))
        logging.error("Uncaught exception:\n%s", msg)
        if sys.stderr is not None:
            try:
                print(msg, file=sys.stderr)
            except Exception:
                pass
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
        logging.log(level, "Qt: %s", sanitize_log_text(message, max_len=1024))

    try:
        qInstallMessageHandler(qt_message_handler)
    except Exception:
        pass

    try:
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    except AttributeError:
        pass

    app = QApplication(sys.argv)
    app.setApplicationName("Holio")
    app.setApplicationVersion("2.0")
    app.setOrganizationName("Holio")

    base_path = _get_base_path()
    icon_path = os.path.join(base_path, "icon.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    try:
        splash_pix = QPixmap(600, 300)
        splash_pix.fill(Qt.GlobalColor.black)
        splash = QSplashScreen(splash_pix)
        splash.showMessage(
            "  Loading Holio...",
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
            Qt.GlobalColor.white,
        )
        splash.show()
        app.processEvents()
    except Exception:
        splash = None

    window = HolioMainWindow()
    if splash:
        splash.finish(window)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
