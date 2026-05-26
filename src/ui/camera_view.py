"""
Camera view widget — displays the composited camera frame (with HUD overlay)
inside a QWidget, preserving aspect ratio.
"""

from __future__ import annotations
from typing import Optional

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QImage, QPainter, QPixmap
from PyQt5.QtWidgets import QSizePolicy, QWidget

from ..bounding_box_tracker import BoundingBox
from ..config import AppConfig
from ..gesture_recognizer import GestureState, GestureType
from ..hand_tracker import HandData
from .overlay_renderer import OverlayRenderer


class CameraView(QWidget):
    """
    Displays the camera feed with all overlays.

    Usage:
        view = CameraView(config)
        view.update_frame(frame, hand, bbox, gesture, fps, latency_ms)
    """

    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.config   = config
        self._renderer = OverlayRenderer(config)
        self._pixmap: Optional[QPixmap] = None
        self._scaled: Optional[QPixmap] = None
        self._scaled_size: Optional[QSize] = None

        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Charcoal fallback — sits behind the camera image.
        self.setAutoFillBackground(True)
        pal = self.palette()
        from PyQt5.QtGui import QColor
        pal.setColor(self.backgroundRole(), QColor("#0E1116"))
        self.setPalette(pal)
        self.setStyleSheet(
            "border-radius:8px; background:#0E1116;"
            "border: 1px solid #232830;"
        )

    # ------------------------------------------------------------------

    def update_frame(self, frame: np.ndarray,
                     hand: Optional[HandData],
                     bbox: BoundingBox,
                     gesture: GestureState,
                     fps: float,
                     latency_ms: float) -> None:
        """Call this from the UI thread each time a processed frame arrives."""
        # Render overlays in-place (frame is not reused after this)
        self._renderer.render(frame, hand, bbox, gesture, fps, latency_ms)

        # BGR → RGB for Qt
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(img)
        self._scaled = None  # invalidate cached scale
        self.update()  # triggers paintEvent

    # ------------------------------------------------------------------

    def resizeEvent(self, event) -> None:
        self._scaled = None  # invalidate on resize
        super().resizeEvent(event)

    def paintEvent(self, event) -> None:
        if self._pixmap is None:
            return
        painter = QPainter(self)

        # Cache the scaled pixmap — only rescale when widget size changes
        if self._scaled is None or self._scaled_size != self.size():
            self._scaled = self._pixmap.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.FastTransformation,
            )
            self._scaled_size = self.size()

        x = (self.width()  - self._scaled.width())  // 2
        y = (self.height() - self._scaled.height()) // 2
        painter.drawPixmap(x, y, self._scaled)

    def sizeHint(self) -> QSize:
        return QSize(960, 540)
