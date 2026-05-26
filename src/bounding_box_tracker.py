"""
Dynamic hand bounding box tracker.

The raw bbox is computed from MediaPipe landmarks, padded, then smoothed
with a 4-channel Kalman filter to eliminate shaking.

All coordinates are *normalised* to [0, 1] (relative to frame dimensions).
"""

from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .config import AppConfig
from .filters import BBoxKalmanFilter
from .hand_tracker import HandData


@dataclass
class BoundingBox:
    x: float = 0.0   # left edge
    y: float = 0.0   # top edge
    w: float = 0.0   # width
    h: float = 0.0   # height

    # ── Derived properties ────────────────────────────────────────────────

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    def is_valid(self) -> bool:
        return self.w > 1e-4 and self.h > 1e-4

    # ── Coordinate conversions ────────────────────────────────────────────

    def to_pixel(self, fw: int, fh: int) -> Tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) in pixel space."""
        return (
            int(self.x  * fw),
            int(self.y  * fh),
            int(self.x2 * fw),
            int(self.y2 * fh),
        )

    def point_to_local(self, px: float, py: float) -> Tuple[float, float]:
        """
        Map a normalised (px, py) to local [0, 1] coords inside the box.
        (0,0) = top-left, (1,1) = bottom-right.
        """
        if not self.is_valid():
            return 0.5, 0.5
        lx = float(np.clip((px - self.x) / self.w, 0.0, 1.0))
        ly = float(np.clip((py - self.y) / self.h, 0.0, 1.0))
        return lx, ly

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x2 and self.y <= py <= self.y2


# ─────────────────────────────── Tracker ────────────────────────────────────

class BoundingBoxTracker:
    """
    Maintains a smoothed bounding box around the detected hand.

    When no hand is present the last known box is returned until
    the timeout elapses, at which point is_valid() returns False.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self._kalman = BBoxKalmanFilter(
            process_noise   = config.bbox_kalman_process_noise,
            measurement_noise = config.bbox_kalman_meas_noise,
        )
        self._box   = BoundingBox()
        self._valid = False
        self._last_update = 0.0

    # ------------------------------------------------------------------

    def update(self, hand: Optional[HandData]) -> Tuple[BoundingBox, bool]:
        """
        Update and return (smoothed_box, is_tracking).
        Call once per processed frame.
        """
        now = time.time()

        if hand is None:
            if now - self._last_update > self.config.bbox_timeout:
                self._valid = False
                self._kalman.reset()
            return self._box, False

        # Confidence gate (permissive — allow edge-of-frame hands through)
        if hand.confidence < self.config.min_detection_confidence * 0.45:
            return self._box, False

        self._last_update = now

        # ── Raw bbox from all 21 landmarks ────────────────────────────────
        coords = hand.all_xy()                        # (21, 2)
        x_min, y_min = coords.min(axis=0)
        x_max, y_max = coords.max(axis=0)

        raw_w = x_max - x_min
        raw_h = y_max - y_min

        # ── Padding ───────────────────────────────────────────────────────
        pad = self.config.bbox_padding
        pad_x = raw_w * pad
        pad_y = raw_h * pad

        px1 = max(0.0, x_min - pad_x)
        py1 = max(0.0, y_min - pad_y)
        px2 = min(1.0, x_max + pad_x)
        py2 = min(1.0, y_max + pad_y)

        pw = px2 - px1
        ph = py2 - py1

        # ── Enforce minimum size ──────────────────────────────────────────
        mn = self.config.bbox_min_size
        if pw < mn:
            cx = px1 + pw * 0.5
            px1 = max(0.0, cx - mn * 0.5)
            pw  = mn
        if ph < mn:
            cy = py1 + ph * 0.5
            py1 = max(0.0, cy - mn * 0.5)
            ph  = mn

        # ── Kalman smoothing ──────────────────────────────────────────────
        sx, sy, sw, sh = self._kalman.update(px1, py1, pw, ph)

        sx = float(np.clip(sx, 0.0, 1.0))
        sy = float(np.clip(sy, 0.0, 1.0))
        sw = float(np.clip(sw, mn, 1.0 - sx))
        sh = float(np.clip(sh, mn, 1.0 - sy))

        self._box   = BoundingBox(x=sx, y=sy, w=sw, h=sh)
        self._valid = True
        return self._box, True

    # ------------------------------------------------------------------

    def reset(self) -> None:
        self._kalman.reset()
        self._valid = False

    @property
    def box(self) -> BoundingBox:
        return self._box

    @property
    def is_tracking(self) -> bool:
        return self._valid
