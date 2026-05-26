"""
Step 1 instrumentation — per-frame click debug logger.

Gated by env var CLICK_DEBUG=1. When disabled, log() is a no-op so there
is zero cost on a normal run. When enabled, appends one CSV row per frame
to logs/click_debug.csv so motion vs. still click behaviour can be
compared after the fact.

Remove this module once the click reliability fix ships.
"""

from __future__ import annotations

import atexit
import csv
import os
import time
from typing import Optional, TextIO


_ENV_FLAG = "CLICK_DEBUG"
_DEFAULT_PATH = "logs/click_debug.csv"

_FIELDS = [
    "t_abs",              # absolute wall time (s)
    "dt_ms",              # gap from previous logged frame (ms)
    "d_ti_raw",           # thumb-index distance in MediaPipe norm coords
    "d_tm_raw",           # thumb-middle distance in MediaPipe norm coords
    "hand_size",          # dist(lm[0], lm[9]) in MediaPipe norm coords
    "pinch_ratio_left",   # d_ti_raw / hand_size
    "pinch_ratio_right",  # d_tm_raw / hand_size
    "cursor_vx_norm",     # per-frame normalized x delta of cursor source
    "cursor_vy_norm",     # per-frame normalized y delta of cursor source
    "cursor_speed_norm",  # hypot of above
    "click_state",        # idle | left_pinched | right_pinched
    "event_emitted",      # none | LEFT_CLICK | RIGHT_CLICK | DOUBLE_CLICK
    "suppressed_reason",  # cooldown | confirm_frames | jumped | none
]


class ClickDebugLogger:
    """CSV logger. Safe to instantiate always — becomes a no-op if disabled."""

    def __init__(self, path: str = _DEFAULT_PATH) -> None:
        self.enabled: bool = os.environ.get(_ENV_FLAG, "").strip() in ("1", "true", "TRUE", "yes")
        self._path: str = path
        self._fh: Optional[TextIO] = None
        self._writer: Optional[csv.DictWriter] = None
        self._last_t: Optional[float] = None
        self._last_src_x: Optional[float] = None
        self._last_src_y: Optional[float] = None
        self._n: int = 0

        if self.enabled:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self._fh = open(path, "w", newline="", buffering=1)
            self._writer = csv.DictWriter(self._fh, fieldnames=_FIELDS)
            self._writer.writeheader()
            atexit.register(self.close)
            print(f"  [CLICK_DEBUG] logging to {path}")

    def log(
        self,
        *,
        d_ti_raw: float,
        d_tm_raw: float,
        hand_size: float,
        cursor_src_x: float,
        cursor_src_y: float,
        click_state: str,
        event_emitted: str = "none",
        suppressed_reason: str = "none",
    ) -> None:
        if not self.enabled or self._writer is None:
            return

        now = time.time()
        dt_ms = 0.0 if self._last_t is None else (now - self._last_t) * 1000.0

        if self._last_src_x is None:
            vx = vy = 0.0
        else:
            vx = cursor_src_x - self._last_src_x
            vy = cursor_src_y - self._last_src_y

        speed = (vx * vx + vy * vy) ** 0.5

        ratio_l = d_ti_raw / hand_size if hand_size > 1e-6 else -1.0
        ratio_r = d_tm_raw / hand_size if hand_size > 1e-6 else -1.0

        self._writer.writerow({
            "t_abs":             f"{now:.4f}",
            "dt_ms":             f"{dt_ms:.2f}",
            "d_ti_raw":          f"{d_ti_raw:.5f}",
            "d_tm_raw":          f"{d_tm_raw:.5f}",
            "hand_size":         f"{hand_size:.5f}",
            "pinch_ratio_left":  f"{ratio_l:.4f}",
            "pinch_ratio_right": f"{ratio_r:.4f}",
            "cursor_vx_norm":    f"{vx:.5f}",
            "cursor_vy_norm":    f"{vy:.5f}",
            "cursor_speed_norm": f"{speed:.5f}",
            "click_state":       click_state,
            "event_emitted":     event_emitted,
            "suppressed_reason": suppressed_reason,
        })

        self._last_t = now
        self._last_src_x = cursor_src_x
        self._last_src_y = cursor_src_y
        self._n += 1

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except Exception:
                pass
            self._fh = None
            self._writer = None
            if self.enabled:
                print(f"  [CLICK_DEBUG] wrote {self._n} rows")
