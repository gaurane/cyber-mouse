"""
Central configuration dataclass for Virtual Trackpad.
All runtime-tunable parameters live here so every module
reads from a single source of truth.
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass, field, asdict


@dataclass
class AppConfig:
    # ── Camera ──────────────────────────────────────────────────────────
    camera_index: int = 0
    target_fps: int = 60
    frame_width: int = 1920
    frame_height: int = 1080

    # ── Hand Tracking (MediaPipe) ────────────────────────────────────────
    max_num_hands: int = 1
    min_detection_confidence: float = 0.55
    min_tracking_confidence: float = 0.45
    model_complexity: int = 1   # 0=lite, 1=full

    # ── Cursor ───────────────────────────────────────────────────────────
    # cursor_mode: "trackpad" = delta-based (like a real trackpad)
    #              "absolute" = hand position maps directly to screen coords
    cursor_mode: str = "trackpad"
    cursor_speed: float = 3.0          # Screen pixels = frame_delta * screen_w * cursor_speed
    smoothing_alpha: float = 0.65      # Legacy, not used directly
    acceleration: float = 1.4          # Velocity threshold gain (1.0 = none)
    dead_zone: float = 0.006           # Min frame-normalised delta before moving

    # ── Absolute Mode ────────────────────────────────────────────────────
    # Active zone margins (fraction of frame): hand inside this box maps to full screen
    absolute_margin_x: float = 0.15    # 15% margin each side (horizontal)
    absolute_margin_y: float = 0.20    # 20% margin each side (vertical)
    absolute_smoothing: int = 7        # Higher = smoother but laggier (1=instant)

    # ── One-Euro Filter (landmark smoothing in frame space) ──────────────
    # These are applied to the raw MediaPipe fingertip coordinate [0,1].
    # min_cutoff controls jitter at rest; beta controls responsiveness at speed.
    # Good defaults for 30-60 fps: min_cutoff=1.5, beta=2.0
    oef_min_cutoff: float = 0.8     # lower = more smoothing at rest
    oef_beta: float = 1.5           # lower = smoother during fast motion
    oef_d_cutoff: float = 1.0

    # ── Bounding Box ─────────────────────────────────────────────────────
    bbox_padding: float = 0.28        # Fractional padding around hand
    bbox_kalman_process_noise: float = 5e-4
    bbox_kalman_meas_noise: float = 0.05
    bbox_min_size: float = 0.06       # Smaller — allow edge-of-frame hands
    bbox_timeout: float = 0.6         # Longer grace period for brief dropouts

    # ── Gesture Thresholds ────────────────────────────────────────────────
    pinch_click_threshold: float = 0.048
    pinch_release_threshold: float = 0.068
    gesture_hold_time: float = 0.08    # Seconds to hold before trigger
    gesture_cooldown: float = 0.40     # Seconds between same-gesture triggers
    screenshot_hold_time: float = 1.5  # Seconds to hold open-palm

    # ── Scroll ───────────────────────────────────────────────────────────
    scroll_speed: float = 3.0
    scroll_ema_alpha: float = 0.25     # lower = smoother scroll output

    # ── Zoom ─────────────────────────────────────────────────────────────
    zoom_sensitivity: float = 0.9
    zoom_ema_alpha: float = 0.4

    # ── Mode ─────────────────────────────────────────────────────────────
    mode: str = "normal"   # "precision" | "normal" | "fast"

    # ── Gesture Toggles ──────────────────────────────────────────────────
    gesture_move_enabled: bool = True
    gesture_click_enabled: bool = True
    gesture_double_click_enabled: bool = True
    gesture_right_click_enabled: bool = True
    gesture_scroll_enabled: bool = True
    gesture_volume_enabled: bool = True
    gesture_screenshot_enabled: bool = True

    # ── UI / Overlay ──────────────────────────────────────────────────────
    show_skeleton: bool = True
    show_bbox: bool = True
    show_fps: bool = True
    show_screen_info: bool = True
    dark_mode: bool = True
    sound_feedback: bool = False

    # ── Advanced ──────────────────────────────────────────────────────────
    process_every_n_frames: int = 1   # Drop frames for lower-end CPUs

    # ─────────────────────────────────────────────────────────────────────

    def apply_mode(self) -> None:
        """Overwrite tunable params based on current mode preset."""
        if self.mode == "precision":
            self.cursor_speed = 1.8
            self.oef_min_cutoff = 0.5
            self.oef_beta = 1.0
            self.dead_zone = 0.009
            self.acceleration = 1.1
            self.pinch_click_threshold = 0.030
            self.gesture_hold_time = 0.10
        elif self.mode == "fast":
            self.cursor_speed = 4.5
            self.oef_min_cutoff = 1.5
            self.oef_beta = 2.5
            self.dead_zone = 0.004
            self.acceleration = 1.8
            self.pinch_click_threshold = 0.030
            self.gesture_hold_time = 0.06
        else:  # normal
            self.cursor_speed = 3.0
            self.oef_min_cutoff = 0.8
            self.oef_beta = 1.5
            self.dead_zone = 0.006
            self.acceleration = 1.4
            self.pinch_click_threshold = 0.030
            self.gesture_hold_time = 0.08

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str = "config.json") -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str = "config.json") -> "AppConfig":
        if not os.path.exists(path):
            return cls()
        with open(path) as f:
            data = json.load(f)
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
