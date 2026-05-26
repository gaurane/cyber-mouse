"""
Processing thread — hand-tracking, gesture recognition, cursor control.

Runs in a background QThread separate from both the camera thread and the
UI thread, so MediaPipe inference never blocks frame rendering.

Frame queue is bounded (maxsize=2) and old frames are dropped to maintain
low-latency responsiveness at the cost of occasional skipped frames.
"""

from __future__ import annotations
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Optional

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from .bounding_box_tracker import BoundingBox, BoundingBoxTracker
from .config import AppConfig
from .cursor_controller import CursorController
from .gesture_recognizer import GestureRecognizer, GestureState
from .hand_tracker import HandData, HandTracker


# ─────────────────────────── Result dataclass ────────────────────────────────

@dataclass
class ProcessingResult:
    hand:       Optional[HandData]
    bbox:       BoundingBox
    is_bbox_valid: bool
    gesture:    GestureState
    latency_ms: float   # wall-clock processing time in milliseconds


# ─────────────────────────── Thread ──────────────────────────────────────────

class ProcessingThread(QThread):
    """
    Signals
    -------
    result_ready(result: ProcessingResult)
        Emitted after each frame is processed.
    """

    result_ready = pyqtSignal(object)   # ProcessingResult

    def __init__(self, config: AppConfig):
        super().__init__()
        self.config      = config
        self._queue: Queue = Queue(maxsize=2)
        self._running    = False
        self._frame_count = 0

        # Heavy objects created lazily in run() (MediaPipe must live in its
        # own thread to avoid cross-thread resource issues on some platforms)
        self._tracker:    Optional[HandTracker]        = None
        self._bbox_track: Optional[BoundingBoxTracker] = None
        self._gesture:    Optional[GestureRecognizer]  = None
        self._cursor:     Optional[CursorController]   = None

    # ------------------------------------------------------------------

    def enqueue(self, frame: np.ndarray, timestamp: float) -> None:
        """Push a frame for processing.  Drops oldest if queue is full."""
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except Empty:
                pass
        try:
            self._queue.put_nowait((frame, timestamp))
        except Exception:
            pass

    # ------------------------------------------------------------------

    def run(self) -> None:
        self._running = True

        # Instantiate pipeline objects in this thread
        self._tracker    = HandTracker(self.config)
        self._bbox_track = BoundingBoxTracker(self.config)
        self._gesture    = GestureRecognizer(self.config)
        self._cursor     = CursorController(self.config)

        skip_counter = 0

        while self._running:
            try:
                frame, ts = self._queue.get(timeout=0.1)
            except Empty:
                continue

            # Optionally skip frames for lower-end hardware
            skip_counter += 1
            if skip_counter < self.config.process_every_n_frames:
                continue
            skip_counter = 0

            t0 = time.perf_counter()

            hand = self._tracker.process(frame)
            bbox, bbox_valid = self._bbox_track.update(hand)
            gesture = self._gesture.process(hand, bbox)
            self._cursor.process(gesture)

            latency_ms = (time.perf_counter() - t0) * 1000.0

            result = ProcessingResult(
                hand=hand,
                bbox=bbox,
                is_bbox_valid=bbox_valid,
                gesture=gesture,
                latency_ms=latency_ms,
            )
            self.result_ready.emit(result)

        # Clean up MediaPipe
        if self._tracker:
            self._tracker.close()

    # ------------------------------------------------------------------

    def stop(self) -> None:
        self._running = False
        self.wait(4000)

    def update_config(self, config: AppConfig) -> None:
        self.config = config
        if self._gesture:
            self._gesture.update_config(config)
        if self._cursor:
            self._cursor.update_config(config)
        if self._bbox_track:
            from .bounding_box_tracker import BoundingBoxTracker as _BT
            self._bbox_track.config = config
