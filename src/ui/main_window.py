"""
Main application window — Pro Utility design.

Layout
──────
┌─ Header  ───────────────────────────────────────────────────┐
│  ◼ Virtual Trackpad     [ Precision Normal Fast ]   FPS  ●  │
├─ Body  ─────────────────────────────────────────────────────┤
│  Camera view (hero)         │  Control panel (380px)        │
├─ Status strip  ─────────────────────────────────────────────┤
│  gesture          shortcuts          latency                 │
└──────────────────────────────────────────────────────────────┘

Background: flat charcoal — camera feed dominates.

Keyboard shortcuts
  Space / P  — toggle panel
  Esc        — pause / resume tracking
  Q          — quit
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt5.QtCore import (
    QEasingCurve, QPropertyAnimation, Qt, QTimer, pyqtProperty, pyqtSlot,
)
from PyQt5.QtGui import QColor, QFont, QKeySequence, QPainter
from PyQt5.QtWidgets import (
    QButtonGroup, QHBoxLayout, QLabel,
    QMainWindow, QPushButton, QShortcut, QSizePolicy,
    QVBoxLayout, QWidget,
)

from ..bounding_box_tracker import BoundingBox
from ..camera_thread import CameraThread
from ..config import AppConfig
from ..gesture_recognizer import GESTURE_LABELS, GestureState, GestureType
from ..hand_tracker import HandData
from ..processing_thread import ProcessingResult, ProcessingThread
from .camera_view import CameraView
from .control_panel import ControlPanel
from .styles import C, FONT_MONO, FONT_UI, PILL_STYLE, build_stylesheet


# ── Flat root background ─────────────────────────────────────────────────────

class _GlassRoot(QWidget):
    """Central widget — flat charcoal. Class name kept for caller compat."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAutoFillBackground(True)
        self.setStyleSheet(f"background: {C['bg']};")

    def stop_animation(self):
        # No-op — kept so MainWindow.closeEvent doesn't break.
        pass


# ── Status dot (small painted circle, optional pulse on state change) ───────

class _Dot(QWidget):
    """6px filled dot rendered with a soft halo. Pure presentational."""

    def __init__(self, color: str = "#5C6370", parent=None):
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self._color = QColor(color)
        self._pulse: float = 0.0
        self._anim = QPropertyAnimation(self, b"pulse", self)
        self._anim.setDuration(300)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)

    def get_pulse(self) -> float:
        return self._pulse

    def set_pulse(self, v: float) -> None:
        self._pulse = float(v)
        self.update()

    pulse = pyqtProperty(float, fget=get_pulse, fset=set_pulse)

    def set_color(self, color: str) -> None:
        new = QColor(color)
        if new != self._color:
            self._color = new
            # Subtle 300ms pulse on change.
            self._anim.stop()
            self._anim.setStartValue(1.0)
            self._anim.setEndValue(0.0)
            self._anim.start()
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        # Halo on pulse.
        if self._pulse > 0.01:
            halo = QColor(self._color)
            halo.setAlphaF(0.35 * self._pulse)
            p.setPen(Qt.NoPen)
            p.setBrush(halo)
            r = int(2 + 5 * self._pulse)
            p.drawEllipse(5 - r, 5 - r, 2 * r, 2 * r)
        # Solid dot.
        p.setPen(Qt.NoPen)
        p.setBrush(self._color)
        p.drawEllipse(2, 2, 6, 6)
        p.end()


# ── Header chrome ────────────────────────────────────────────────────────────

class _Logo(QLabel):
    """Small filled square — clean, premium feel, no glyph."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(20, 20)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C["cyan"]))
        p.drawRoundedRect(2, 2, 16, 16, 4, 4)
        # Inner notch — subtle hint of activity.
        p.setBrush(QColor(C["bg"]))
        p.drawRoundedRect(7, 7, 6, 6, 1.5, 1.5)
        p.end()


class _FpsBadge(QLabel):
    """Numeric FPS — SF Mono tabular, semantic color, no chrome."""

    _BASE = (
        f"font-family:{FONT_MONO}; font-size:12px; font-weight:600;"
        "letter-spacing:0px; padding:0 4px;"
    )

    def __init__(self, parent=None):
        super().__init__("— FPS", parent)
        self.setStyleSheet(f"color:{C['text2']}; {self._BASE}")
        self.setAlignment(Qt.AlignCenter)

    def update_fps(self, fps: float):
        self.setText(f"{fps:>2.0f} FPS")
        color = (C["green"]  if fps >= 25
                 else C["yellow"] if fps >= 15
                 else C["red"])
        self.setStyleSheet(f"color:{color}; {self._BASE}")


class _StatusPill(QWidget):
    """Status indicator: dot + label, subtle bg surface."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 10, 4)
        lay.setSpacing(7)
        self.setStyleSheet(
            f"background:{C['surface2']};"
            f"border:1px solid {C['border']}; border-radius:6px;"
        )
        self._dot = _Dot(C["text3"])
        self._label = QLabel("No Camera")
        self._label.setStyleSheet(
            f"color:{C['text2']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:12px; font-weight:500;"
        )
        lay.addWidget(self._dot, 0, Qt.AlignVCenter)
        lay.addWidget(self._label, 0, Qt.AlignVCenter)

    def _set(self, color_key: str, text: str):
        color = C.get(color_key, C["text3"])
        self._dot.set_color(color)
        self._label.setText(text)
        self._label.setStyleSheet(
            f"color:{C['text']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:12px; font-weight:500;"
        )

    def set_tracking(self):
        self._set("green", "Tracking")

    def set_no_hand(self):
        self._set("yellow", "No Hand")

    def set_error(self, msg: str = "Camera Error"):
        self._set("red", msg)


# ── Header bar ────────────────────────────────────────────────────────────────

class _HeaderBar(QWidget):
    mode_changed = None   # set by MainWindow after construction

    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.setFixedHeight(56)
        self.setStyleSheet(
            f"background:{C['bg2']};"
            f"border-bottom:1px solid {C['border']};"
        )

        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 0, 18, 0)
        lay.setSpacing(10)

        # Logo + title
        logo = _Logo()
        title = QLabel("Virtual Trackpad")
        title.setStyleSheet(
            f"color:{C['text']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:14px; font-weight:600;"
            f"letter-spacing:-0.1px;"
        )
        sub = QLabel("Hand-tracked cursor control")
        sub.setStyleSheet(
            f"color:{C['text3']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:12px; font-weight:400;"
        )
        # Subtle middot separator before subtitle.
        sep = QLabel("·")
        sep.setStyleSheet(f"color:{C['text3']}; background:transparent; font-size:12px;")

        lay.addWidget(logo)
        lay.addSpacing(2)
        lay.addWidget(title)
        lay.addWidget(sep)
        lay.addWidget(sub)
        lay.addStretch()

        # Mode segmented control (Precision / Normal / Fast)
        seg = QWidget()
        seg.setStyleSheet(
            f"background:{C['bg']}; border:1px solid {C['border']};"
            f"border-radius:8px;"
        )
        seg_lay = QHBoxLayout(seg)
        seg_lay.setContentsMargins(2, 2, 2, 2)
        seg_lay.setSpacing(0)

        self._btn_precision = self._seg("Precision")
        self._btn_normal    = self._seg("Normal")
        self._btn_fast      = self._seg("Fast")
        self._mode_grp = QButtonGroup(self)

        for btn in (self._btn_precision, self._btn_normal, self._btn_fast):
            self._mode_grp.addButton(btn)
            seg_lay.addWidget(btn)

        cur = config.mode
        if cur == "precision": self._btn_precision.setChecked(True)
        elif cur == "fast":    self._btn_fast.setChecked(True)
        else:                  self._btn_normal.setChecked(True)

        lay.addWidget(seg)
        lay.addSpacing(8)

        # FPS + status
        self.fps_badge = _FpsBadge()
        self.status_pill = _StatusPill()
        lay.addWidget(self.fps_badge)
        lay.addSpacing(6)
        lay.addWidget(self.status_pill)

        # Wire mode buttons
        self._btn_precision.clicked.connect(lambda: self._on_mode("precision"))
        self._btn_normal.clicked.connect(   lambda: self._on_mode("normal"))
        self._btn_fast.clicked.connect(     lambda: self._on_mode("fast"))

    @staticmethod
    def _seg(text: str) -> QPushButton:
        """One segment of the mode segmented control."""
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setFixedHeight(26)
        btn.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: none;
                border-radius: 6px;
                padding: 0 14px;
                color: {C['text2']};
                font-family: {FONT_UI};
                font-size: 12px;
                font-weight: 500;
            }}
            QPushButton:checked {{
                background: {C['surface3']};
                color: {C['text']};
                font-weight: 600;
            }}
            QPushButton:hover:!checked {{
                color: {C['text']};
            }}
        """)
        return btn

    def _on_mode(self, mode: str):
        self.config.mode = mode
        self.config.apply_mode()
        if self.mode_changed:
            self.mode_changed()


# ── Bottom status strip ───────────────────────────────────────────────────────

class _StatusStrip(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(32)
        self.setStyleSheet(
            f"background:{C['bg2']};"
            f"border-top:1px solid {C['border']};"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 0, 18, 0)

        self._gesture_lbl = QLabel("Gesture · —")
        self._gesture_lbl.setStyleSheet(
            f"color:{C['text2']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:12px; font-weight:500;"
        )

        self._latency_lbl = QLabel("— ms")
        self._latency_lbl.setStyleSheet(
            f"color:{C['text3']}; background:transparent;"
            f"font-family:{FONT_MONO}; font-size:12px; font-weight:500;"
        )
        self._latency_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._hint = QLabel("Space  panel    F  fullscreen    Esc  pause    Q  quit")
        self._hint.setStyleSheet(
            f"color:{C['text3']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:11px; font-weight:400;"
            f"letter-spacing:0.2px;"
        )
        self._hint.setAlignment(Qt.AlignCenter)

        lay.addWidget(self._gesture_lbl, 1)
        lay.addWidget(self._hint, 2)
        lay.addWidget(self._latency_lbl, 1)

    def update(self, gesture: GestureType, latency_ms: float):
        label = GESTURE_LABELS.get(gesture, "—")
        self._gesture_lbl.setText(f"Gesture · {label}")

        lat_color = (C["green"]  if latency_ms < 20
                     else C["yellow"] if latency_ms < 50
                     else C["red"])
        self._latency_lbl.setStyleSheet(
            f"color:{lat_color}; background:transparent;"
            f"font-family:{FONT_MONO}; font-size:12px; font-weight:500;"
        )
        self._latency_lbl.setText(f"{latency_ms:>4.1f} ms")


# ═══════════════════════════════════════════════════════════════════════════════
# Main window
# ═══════════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):

    def __init__(self, config: AppConfig):
        super().__init__()
        self.config = config
        self._fps   = 0.0
        self._latency = 0.0
        self._last_gesture = GestureType.IDLE
        self._last_tracking = False
        self._current_frame: Optional[np.ndarray] = None

        self._setup_ui()
        self._setup_threads()
        self._setup_shortcuts()
        self.setStyleSheet(build_stylesheet(config.dark_mode))
        self.setWindowTitle("Virtual Trackpad")
        self.resize(1380, 820)
        self.setMinimumSize(900, 550)

    # ── UI construction ───────────────────────────────────────────────────

    def _setup_ui(self):
        self._root = _GlassRoot()
        self.setCentralWidget(self._root)
        root_lay = QVBoxLayout(self._root)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        # Header
        self._header = _HeaderBar(self.config)
        self._header.mode_changed = self._on_config_changed
        root_lay.addWidget(self._header)

        # Body: camera | panel
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        body_lay = QHBoxLayout(body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)

        # Camera viewer (hero)
        cam_container = QWidget()
        cam_container.setStyleSheet("background: transparent;")
        cam_lay = QVBoxLayout(cam_container)
        cam_lay.setContentsMargins(16, 16, 8, 16)

        self._camera_view = CameraView(self.config)
        cam_lay.addWidget(self._camera_view)

        # Right panel
        self._panel = ControlPanel(self.config)
        self._panel.config_changed.connect(self._on_config_changed)

        body_lay.addWidget(cam_container, 1)
        body_lay.addWidget(self._panel,   0)
        root_lay.addWidget(body, 1)

        # Status strip
        self._strip = _StatusStrip()
        root_lay.addWidget(self._strip)

        # Periodic UI updates
        self._timer = QTimer(self)
        self._timer.setInterval(33)   # ~30 Hz header / status refresh
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    # ── Thread wiring ─────────────────────────────────────────────────────

    def _setup_threads(self):
        self._cam = CameraThread(
            camera_index=self.config.camera_index,
            target_fps=self.config.target_fps,
            width=self.config.frame_width,
            height=self.config.frame_height,
        )
        self._cam.fps_updated.connect(self._on_fps, Qt.QueuedConnection)
        self._cam.error.connect(self._on_camera_error, Qt.QueuedConnection)
        self._cam.frame_ready.connect(self._on_raw_frame, Qt.QueuedConnection)

        self._proc = ProcessingThread(self.config)
        self._proc.result_ready.connect(self._on_result, Qt.QueuedConnection)
        self._cam.frame_ready.connect(self._proc.enqueue, Qt.QueuedConnection)

        self._proc.start()
        self._cam.start()

    # ── Shortcuts ─────────────────────────────────────────────────────────

    def _setup_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._toggle_panel)
        QShortcut(QKeySequence("P"),          self, activated=self._toggle_panel)
        QShortcut(QKeySequence(Qt.Key_Escape),self, activated=self._toggle_tracking)
        QShortcut(QKeySequence("Q"),          self, activated=self.close)
        QShortcut(QKeySequence("F"),          self, activated=self._toggle_fullscreen)
        QShortcut(QKeySequence("F11"),        self, activated=self._toggle_fullscreen)

    # ── Slots ─────────────────────────────────────────────────────────────

    @pyqtSlot(object)
    def _on_result(self, result: ProcessingResult):
        self._latency = result.latency_ms
        self._last_gesture = result.gesture.gesture
        self._last_tracking = result.gesture.is_tracking

        frame = self._current_frame
        if frame is not None:
            self._camera_view.update_frame(
                frame.copy(),
                result.hand,
                result.bbox,
                result.gesture,
                self._fps,
                result.latency_ms,
            )

    @pyqtSlot(np.ndarray, float)
    def _on_raw_frame(self, frame: np.ndarray, ts: float):
        self._current_frame = frame

    @pyqtSlot(float)
    def _on_fps(self, fps: float):
        self._fps = fps

    @pyqtSlot(str)
    def _on_camera_error(self, msg: str):
        self._header.status_pill.set_error(msg)

    @pyqtSlot()
    def _on_config_changed(self):
        self._proc.update_config(self.config)

    def _toggle_panel(self):
        self._panel.setVisible(not self._panel.isVisible())

    def _toggle_tracking(self):
        self.config.gesture_move_enabled = not self.config.gesture_move_enabled

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    # ── Periodic tick ─────────────────────────────────────────────────────

    @pyqtSlot()
    def _tick(self):
        self._header.fps_badge.update_fps(self._fps)

        if self._last_tracking:
            self._header.status_pill.set_tracking()
            self._panel.set_tracking(True)
        else:
            self._header.status_pill.set_no_hand()
            self._panel.set_tracking(False)

        label = GESTURE_LABELS.get(self._last_gesture, "Idle")
        self._panel.set_gesture(label)
        self._strip.update(self._last_gesture, self._latency)

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def closeEvent(self, event):
        self._timer.stop()
        self._root.stop_animation()
        self._cam.stop()
        self._proc.stop()
        self.config.save()
        event.accept()
