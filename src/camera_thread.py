"""
Camera capture thread.

Runs in a background QThread; emits `frame_ready` as fast as the webcam
allows (up to target_fps), then discards if the consumer is busy.
"""

from __future__ import annotations
import time
from collections import deque
from typing import Deque

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal


class CameraThread(QThread):
    """
    Signals
    -------
    frame_ready(frame: np.ndarray, timestamp: float)
        Emitted for each captured frame (BGR, HWC uint8).
        Frame is already horizontally flipped (mirror mode).
    fps_updated(fps: float)
        Emitted ~twice per second with the measured capture FPS.
    error(message: str)
        Emitted if the camera cannot be opened or read fails.
    """

    frame_ready = pyqtSignal(np.ndarray, float)
    fps_updated = pyqtSignal(float)
    error       = pyqtSignal(str)

    def __init__(self, camera_index: int = 0,
                 target_fps: int = 120,
                 width: int = 1280,
                 height: int = 720):
        super().__init__()
        self.camera_index = camera_index
        self.target_fps   = target_fps
        self.width        = width
        self.height       = height

        self._running     = False
        self._fps: float  = 0.0

    # ------------------------------------------------------------------

    def run(self) -> None:
        self._running = True

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error.emit(f"Cannot open camera {self.camera_index}")
            return

        # Request high-speed capture
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS,          self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # Minimise latency
        try:
            cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
        except Exception:
            pass

        frame_times: Deque[float] = deque(maxlen=60)
        last_fps_emit = time.perf_counter()

        while self._running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.002)
                continue

            ts = time.perf_counter()
            frame_times.append(ts)

            # Mirror (more intuitive for the user)
            frame = cv2.flip(frame, 1)
            self.frame_ready.emit(frame, ts)

            # FPS reporting
            if ts - last_fps_emit >= 0.5 and len(frame_times) >= 2:
                span = frame_times[-1] - frame_times[0]
                if span > 0:
                    self._fps = (len(frame_times) - 1) / span
                    self.fps_updated.emit(self._fps)
                last_fps_emit = ts

        cap.release()

    # ------------------------------------------------------------------

    def stop(self) -> None:
        self._running = False
        self.wait(3000)

    @property
    def fps(self) -> float:
        return self._fps
