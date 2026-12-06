"""
Holio - PyQt6 Main Entry Point
"""
import faulthandler
import logging
import math
import os
import sys
import traceback
from logging.handlers import RotatingFileHandler

from PyQt6.QtCore import QPointF, QRectF, Qt, QtMsgType, qInstallMessageHandler
from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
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


def _splash_pixmap(ratio: float) -> QPixmap:
    """Dark startup card: a halftone dot field growing to the right, plus the Holio wordmark."""
    w, h = 620, 300
    pixmap = QPixmap(int(w * ratio), int(h * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(QColor("#141518"))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    pitch = 16
    for row in range(h // pitch + 1):
        for col in range(w // pitch + 1):
            x = col * pitch + pitch / 2
            y = row * pitch + pitch / 2
            t = min(1.0, max(0.0, (x - 0.38 * w) / (0.62 * w)))
            r = 0.44 * pitch * t * (0.7 + 0.3 * math.cos(math.pi * (y / h - 0.5)))
            if r > 0.8:
                painter.setBrush(QColor(59, 130, 246, int(70 + 120 * t)))
                painter.drawEllipse(QPointF(x, y), r, r)
    painter.setPen(QColor("#ffffff"))
    painter.setFont(QFont("Segoe UI", 40, QFont.Weight.DemiBold))
    left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    painter.drawText(QRectF(40, 78, w - 80, 80), left, "Holio")
    painter.setPen(QColor("#9aa0a6"))
    painter.setFont(QFont("Segoe UI", 12))
    painter.drawText(QRectF(43, 152, w - 80, 30), left, "Images into perforation patterns")
    painter.end()
    return pixmap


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
        splash = QSplashScreen(_splash_pixmap(app.devicePixelRatio()))
        splash.showMessage(
            "  Loading...\n",
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
            QColor("#9aa0a6"),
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
