#!/usr/bin/env python3
"""
Virtual Trackpad — CNN-powered hand gesture mouse controller.

Entry point.  Loads config, launches the Qt application.
"""

import sys
import os

# Allow running from the project root without installing the package
sys.path.insert(0, os.path.dirname(__file__))

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from src.config import AppConfig
from src.ui.main_window import MainWindow


def _print_banner() -> None:
    print()
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║              VIRTUAL TRACKPAD — AI Hand Gesture Controller   ║")
    print("  ║          OpenCV + MediaPipe + PyQt5  |  macOS-Ready          ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")
    print()
    print("  CORE MOUSE")
    print("  ──────────────────────────────────────────────────────────────")
    print("  Only Index finger up              Move cursor")
    print("  Pinch Thumb to Index tip          Left click")
    print("  Two quick Thumb+Index pinches     Double click")
    print("  Pinch Thumb to Middle tip         Right click")
    print()
    print("  NAVIGATION")
    print("  ──────────────────────────────────────────────────────────────")
    print("  Index + Middle up, hand up/down   Scroll up / down")
    print()
    print("  CONTROLS")
    print("  ──────────────────────────────────────────────────────────────")
    print("  L-pose (Thumb+Index extended)     Volume control")
    print("    spread fingers apart            Volume up")
    print("    bring fingers together          Volume down")
    print()
    print("  EXTRA")
    print("  ──────────────────────────────────────────────────────────────")
    print("  3-finger pinch (Thumb+Index+Middle) Screenshot")
    print()
    print("  Keyboard:  Space/P = toggle panel  |  Esc = pause  |  Q = quit")
    print()


def main() -> None:
    _print_banner()

    # High-DPI support
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps,    True)

    app = QApplication(sys.argv)
    app.setApplicationName("Virtual Trackpad")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("VirtualTrackpad")

    # Load (or create) persisted config
    config = AppConfig.load("config.json")
    config.apply_mode()

    print(f"  [INFO] Screen resolution: {config.frame_width}x{config.frame_height} capture")
    print(f"  [INFO] Mode: {config.mode}  |  Cursor: {config.cursor_mode}")
    print()

    window = MainWindow(config)
    window.showMaximized()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
