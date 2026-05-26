"""
MediaPipe Tasks-API hand tracker (compatible with mediapipe >= 0.10).

The model file `hand_landmarker.task` must be present at:
  • PROJECT_ROOT/hand_landmarker.task, or
  • the current working directory.

Download it from:
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
"""

from __future__ import annotations
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .config import AppConfig

# ── Tasks API imports ─────────────────────────────────────────────────────────
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision

RunningMode = _mp_vision.RunningMode

# ── Canonical hand connections (same as legacy solutions.hands) ───────────────
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm
    (5, 9), (9, 13), (13, 17),
]

# ── Landmark index tables ─────────────────────────────────────────────────────
FINGERTIPS  = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]
FINGER_MCPS = [2, 5,  9, 13, 17]


# ─────────────────────────────── Data types ──────────────────────────────────

@dataclass
class Landmark:
    x: float    # normalised [0, 1] along image width
    y: float    # normalised [0, 1] along image height
    z: float    # relative depth (negative = closer to camera)

    def xy(self) -> Tuple[float, float]:
        return self.x, self.y

    def arr(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float32)


@dataclass
class HandData:
    landmarks:  List[Landmark]
    confidence: float          # handedness classification score
    handedness: str            # "Left" or "Right"
    timestamp:  float = field(default_factory=time.time)

    # ── Convenience accessors ─────────────────────────────────────────────

    def lm(self, idx: int) -> Landmark:
        return self.landmarks[idx]

    def tip(self, finger: int) -> Landmark:
        """Fingertip.  finger: 0=thumb … 4=pinky"""
        return self.landmarks[FINGERTIPS[finger]]

    def pip(self, finger: int) -> Landmark:
        return self.landmarks[FINGER_PIPS[finger]]

    def mcp(self, finger: int) -> Landmark:
        return self.landmarks[FINGER_MCPS[finger]]

    def wrist(self) -> Landmark:
        return self.landmarks[0]

    def all_xy(self) -> np.ndarray:
        """Return (21, 2) float32 array of (x, y) normalised positions."""
        return np.array([[lm.x, lm.y] for lm in self.landmarks],
                        dtype=np.float32)


# ─────────────────────────────── Tracker ────────────────────────────────────

def _find_model() -> str:
    candidates = [
        os.path.join(os.path.dirname(os.path.dirname(__file__)),
                     "hand_landmarker.task"),
        os.path.join(os.getcwd(), "hand_landmarker.task"),
        "hand_landmarker.task",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "hand_landmarker.task not found.  Download it with:\n"
        "  curl -L https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        " -o hand_landmarker.task"
    )


class HandTracker:
    """
    Wraps the MediaPipe Tasks HandLandmarker.

    Call process(frame) once per BGR frame; returns HandData or None.
    Uses VIDEO mode for inter-frame tracking (lower jitter than IMAGE mode).
    """

    def __init__(self, config: AppConfig):
        self.config = config
        model_path  = _find_model()

        base_opts = _mp_python.BaseOptions(model_asset_path=model_path)
        opts = _mp_vision.HandLandmarkerOptions(
            base_options                = base_opts,
            running_mode               = RunningMode.VIDEO,
            num_hands                  = config.max_num_hands,
            min_hand_detection_confidence = config.min_detection_confidence,
            min_hand_presence_confidence  = 0.5,
            min_tracking_confidence       = config.min_tracking_confidence,
        )
        self._landmarker = _mp_vision.HandLandmarker.create_from_options(opts)
        self._last: Optional[HandData] = None
        self._frame_ts_ms: int = 0   # monotonically increasing timestamp (ms)

    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> Optional[HandData]:
        """
        Run hand detection on *frame* (BGR, HWC uint8).
        Returns HandData if a hand is detected, else None.
        """
        # MediaPipe expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires strictly increasing timestamps
        self._frame_ts_ms += 1
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts_ms)

        if not result.hand_landmarks:
            self._last = None
            return None

        # Take first (most confident) hand
        lms  = result.hand_landmarks[0]
        hand = result.handedness[0][0]

        landmarks = [Landmark(lm.x, lm.y, lm.z) for lm in lms]
        data = HandData(
            landmarks  = landmarks,
            confidence = hand.score,
            handedness = hand.category_name,   # "Left" or "Right"
        )
        self._last = data
        return data

    # ------------------------------------------------------------------

    @property
    def last(self) -> Optional[HandData]:
        return self._last

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()
