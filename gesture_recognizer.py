"""
Gesture recognizer v2 — two-phase gesture model.

Every gesture has:
  Phase 1 (Aim / Safety)  — a specific hand pose detected
  Phase 2 (Execute / Trigger) — a transition, snap, tap, or hold

Architecture
------------
1. _fingers_extended()        — per-finger booleans
2. _detect_poses()            — classify raw hand shape into pose flags
3. Priority-based state machine with transition tracking
4. GestureDebouncer           — hold-time + cooldown
5. GestureRecognizer          — top-level; also smooths cursor & scroll
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

import numpy as np

from .bounding_box_tracker import BoundingBox
from .click_debug import ClickDebugLogger
from .config import AppConfig
from .filters import EMAFilter, OneEuroFilter2D
from .hand_tracker import HandData, Landmark


# ─────────────────────────────── Gesture types ───────────────────────────────

class GestureType(Enum):
    IDLE         = auto()
    MOVE         = auto()      # Only index finger up — cursor follows index tip
    LEFT_CLICK   = auto()      # Thumb + Index pinch
    DOUBLE_CLICK = auto()      # Rapid double thumb + index pinch
    RIGHT_CLICK  = auto()      # Thumb + Middle pinch
    SCROLL       = auto()      # Index + Middle up, vertical hand motion
    VOLUME_UP    = auto()      # Thumb + Index L-pose, distance increasing
    VOLUME_DOWN  = auto()      # Thumb + Index L-pose, distance decreasing
    SCREENSHOT   = auto()      # 3-finger pinch (Thumb + Index + Middle)


GESTURE_LABELS: Dict[GestureType, str] = {
    GestureType.IDLE:         "Idle",
    GestureType.MOVE:         "Move",
    GestureType.LEFT_CLICK:   "Left Click",
    GestureType.DOUBLE_CLICK: "Double Click",
    GestureType.RIGHT_CLICK:  "Right Click",
    GestureType.SCROLL:       "Scroll",
    GestureType.VOLUME_UP:    "Vol +",
    GestureType.VOLUME_DOWN:  "Vol −",
    GestureType.SCREENSHOT:   "Screenshot",
}


@dataclass
class GestureState:
    gesture:        GestureType = GestureType.IDLE
    confidence:     float       = 0.0
    cursor_x:       float       = 0.5
    cursor_y:       float       = 0.5
    scroll_delta_y: float       = 0.0
    scroll_delta_x: float       = 0.0
    zoom_delta:     float       = 0.0
    is_tracking:    bool        = False
    hold_progress:  float       = 0.0   # 0→1 for visual progress ring


# ─────────────────────────── Thresholds ─────────────────────────────────────

THRESH_PINCH         = 0.030   # max distance for thumb+finger pinch (per spec)
THRESH_PINCH_RELEASE = 0.050   # hysteresis: release pinch above this
PINCH_CONFIRM_FRAMES = 2       # consecutive frames pinch must be held before fire
MIN_CLICK_INTERVAL   = 0.30    # seconds between successive click fires (per spec)
THRESH_VOL_MIN_DIST  = 0.10    # min thumb-index distance to enter volume L-pose
THRESH_VOL_STEP      = 0.025   # change in dist that emits one volume step
MIN_VOLUME_INTERVAL  = 0.12    # seconds between successive volume emits
VOL_HOLD_TIME        = 0.35    # seconds to hold L-pose before activating volume
DOUBLE_CLICK_WINDOW  = 0.50    # seconds between two clicks to count as double (per spec)
THRESH_3PINCH        = 0.030   # tighter for 3-finger screenshot pinch (per spec)
SCREENSHOT_HOLD_TIME = 0.50    # 3-pinch must be sustained 0.5 s (per spec)
SCREENSHOT_COOLDOWN  = 2.50    # seconds between successive screenshot fires
THRESH_HAND_JUMP     = 0.18    # if index tip moves more than this in one frame,
                                # treat as a tracking jump and skip the frame
THRESH_SCROLL_DELTA  = 0.010   # min normalized hand movement to emit a scroll step


# ─────────────────────────── Helper functions ────────────────────────────────

def _dist(a: Landmark, b: Landmark) -> float:
    return float(np.hypot(a.x - b.x, a.y - b.y))


def _fingers_extended(hand: HandData) -> List[bool]:
    result = []
    # Thumb: tip.x vs IP.x with handedness
    tip, ip = hand.landmarks[4], hand.landmarks[3]
    if hand.handedness == "Right":
        result.append(tip.x < ip.x - 0.01)
    else:
        result.append(tip.x > ip.x + 0.01)
    # Index–pinky: tip.y < pip.y
    for tip_i, pip_i in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        result.append(hand.landmarks[tip_i].y < hand.landmarks[pip_i].y - 0.01)
    return result


# ─────────────────────────────── Debouncer ───────────────────────────────────

class GestureDebouncer:
    def __init__(self, hold_time: float = 0.08, cooldown: float = 0.30):
        self.hold_time = hold_time
        self.cooldown  = cooldown
        self._pending:       Optional[GestureType] = None
        self._pending_since: float = 0.0
        self._last_fired:    Dict[GestureType, float] = {}
        self._active:        GestureType = GestureType.IDLE

    def update(self, raw: GestureType) -> Tuple[GestureType, bool, float]:
        now = time.time()
        if raw != self._pending:
            self._pending       = raw
            self._pending_since = now
        hold_elapsed = now - self._pending_since
        hold_progress = min(1.0, hold_elapsed / self.hold_time) if self.hold_time > 0 else 1.0
        if self._pending != GestureType.IDLE and hold_elapsed >= self.hold_time:
            last = self._last_fired.get(self._pending, 0.0)
            if now - last >= self.cooldown:
                is_new = (self._active != self._pending)
                self._last_fired[self._pending] = now
                self._active = self._pending
                return self._pending, is_new, hold_progress
            return self._active, False, hold_progress
        self._active = GestureType.IDLE
        return GestureType.IDLE, False, hold_progress

    def force_cooldown(self, gesture: GestureType) -> None:
        self._last_fired[gesture] = time.time()


# ───────────────────────────── Recognizer ────────────────────────────────────

class GestureRecognizer:

    def __init__(self, config: AppConfig):
        self.config = config

        # Cursor filter (OEF on index tip)
        self._cursor_oef = OneEuroFilter2D(
            freq=60.0,
            min_cutoff=config.oef_min_cutoff,
            beta=config.oef_beta,
            d_cutoff=config.oef_d_cutoff,
        )

        # Scroll
        self._scroll_ref_y: Optional[float] = None
        self._scroll_ref_x: Optional[float] = None
        self._scroll_ema_y = EMAFilter(config.scroll_ema_alpha)
        self._scroll_ema_x = EMAFilter(config.scroll_ema_alpha)

        # Pinch state (frame-counter based confirmation)
        self._left_pinch_active     = False
        self._left_pinch_frames     = 0     # consecutive frames pinch detected
        self._right_pinch_active    = False
        self._right_pinch_frames    = 0
        self._screenshot_active     = False
        self._3pinch_started_t      = 0.0   # when current 3-pinch began
        self._last_screenshot_t     = 0.0   # for cooldown
        self._last_left_click_t:  float = 0.0   # for double-click detection
        self._last_click_fire_t:  float = 0.0   # for min-interval throttle

        # Hand stability — track previous index tip for jump detection
        self._prev_ix_x: Optional[float] = None
        self._prev_ix_y: Optional[float] = None

        # Volume L-pose state machine
        self._vol_pose_start: Optional[float] = None
        self._vol_active:     bool            = False
        self._vol_ref_dist:   Optional[float] = None
        self._last_volume_fire_t: float       = 0.0

        self._last_frame_t    = 0.0

        # Debouncers (cooldown only — pinch transitions are already discrete)
        self._screenshot_db = GestureDebouncer(hold_time=0.10, cooldown=1.20)

        # Step 1 instrumentation — zero-cost no-op unless CLICK_DEBUG=1
        self._click_dbg = ClickDebugLogger()

    # ------------------------------------------------------------------

    def process(self, hand: Optional[HandData], bbox: BoundingBox) -> GestureState:
        # Step 1 instrumentation wrapper — snapshot pre-state, delegate,
        # then log one row per frame with raw click metrics + derived
        # state. No-op when CLICK_DEBUG env var is unset.
        pre_left_active  = self._left_pinch_active
        pre_right_active = self._right_pinch_active
        pre_last_fire_t  = self._last_click_fire_t

        state = self._process_core(hand, bbox)

        if self._click_dbg.enabled and hand is not None and hand.landmarks:
            self._emit_click_debug(
                hand, state,
                pre_left_active, pre_right_active, pre_last_fire_t,
            )
        return state

    def _emit_click_debug(
        self,
        hand: HandData,
        state: GestureState,
        pre_left_active: bool,
        pre_right_active: bool,
        pre_last_fire_t: float,
    ) -> None:
        lm = hand.landmarks
        d_ti = _dist(lm[4], lm[8])
        d_tm = _dist(lm[4], lm[12])
        hand_size = _dist(lm[0], lm[9])
        # Same cursor source blend as _process_core (tip+pip) — so velocity
        # in the CSV reflects the actual input to the cursor pipeline.
        src_x = 0.65 * lm[8].x + 0.35 * lm[6].x
        src_y = 0.65 * lm[8].y + 0.35 * lm[6].y

        if self._left_pinch_active:
            click_state = "left_pinched"
        elif self._right_pinch_active:
            click_state = "right_pinched"
        else:
            click_state = "idle"

        if state.gesture == GestureType.LEFT_CLICK:
            event = "LEFT_CLICK"
        elif state.gesture == GestureType.RIGHT_CLICK:
            event = "RIGHT_CLICK"
        elif state.gesture == GestureType.DOUBLE_CLICK:
            event = "DOUBLE_CLICK"
        else:
            event = "none"

        # Diagnose WHY a pinch-closed frame didn't emit. This is the key
        # signal for Step 1: if ratio is clearly below threshold but
        # event==none repeatedly, the reason column tells us which gate
        # swallowed it (cooldown vs. confirm_frames vs. jumped).
        reason = "none"
        is_left_pinch  = d_ti < THRESH_PINCH
        is_right_pinch = d_tm < THRESH_PINCH and d_ti > THRESH_PINCH_RELEASE
        now = time.time()
        if is_left_pinch and event == "none" and not pre_left_active:
            if (now - pre_last_fire_t) < MIN_CLICK_INTERVAL:
                reason = "cooldown"
            elif self._left_pinch_frames < PINCH_CONFIRM_FRAMES:
                reason = "confirm_frames"
        elif is_right_pinch and event == "none" and not pre_right_active:
            if (now - pre_last_fire_t) < MIN_CLICK_INTERVAL:
                reason = "cooldown"
            elif self._right_pinch_frames < PINCH_CONFIRM_FRAMES:
                reason = "confirm_frames"

        self._click_dbg.log(
            d_ti_raw=d_ti,
            d_tm_raw=d_tm,
            hand_size=hand_size,
            cursor_src_x=src_x,
            cursor_src_y=src_y,
            click_state=click_state,
            event_emitted=event,
            suppressed_reason=reason,
        )

    def _process_core(self, hand: Optional[HandData], bbox: BoundingBox) -> GestureState:
        if hand is None or not bbox.is_valid():
            self._reset_transient()
            return GestureState(is_tracking=False)

        # Permissive confidence gate so edge-of-frame hands still control cursor
        min_conf = self.config.min_detection_confidence * 0.45
        if hand.confidence < min_conf:
            self._reset_transient()
            return GestureState(is_tracking=False)

        now     = time.time()
        fingers = _fingers_extended(hand)
        thumb, index, middle, ring, pinky = fingers

        lm     = hand.landmarks
        th_tip = lm[4]
        ix_tip = lm[8]
        md_tip = lm[12]

        # Key distances
        d_ti = _dist(th_tip, ix_tip)   # thumb ↔ index
        d_tm = _dist(th_tip, md_tip)   # thumb ↔ middle
        d_im = _dist(ix_tip, md_tip)   # index ↔ middle


        # ── Stable cursor reference point ────────────────────────────────
        # Using the bare index TIP (lm[8]) is jittery for clicks because
        # the tip physically curls toward the thumb during a pinch — the
        # cursor drifts a few pixels away from the target right at click time.
        # We blend TIP with PIP (lm[6]) so the cursor follows the *direction*
        # the finger is pointing rather than the bending tip joint.
        ix_pip = lm[6]
        cursor_src_x = 0.65 * ix_tip.x + 0.35 * ix_pip.x
        cursor_src_y = 0.65 * ix_tip.y + 0.35 * ix_pip.y

        # ── Hand stability check: detect tracking jumps ───────────────────
        # If the cursor reference jumps too far in one frame, MediaPipe likely
        # mis-tracked. Skip this frame's cursor update to avoid teleports.
        jumped = False
        if self._prev_ix_x is not None:
            move = math.hypot(cursor_src_x - self._prev_ix_x,
                              cursor_src_y - self._prev_ix_y)
            if move > THRESH_HAND_JUMP:
                jumped = True
        self._prev_ix_x = cursor_src_x
        self._prev_ix_y = cursor_src_y

        # ── Cursor position (OEF-smoothed stable reference) ──────────────
        sx, sy = self._cursor_oef.filter(cursor_src_x, cursor_src_y, timestamp=now)
        state = GestureState(cursor_x=sx, cursor_y=sy, is_tracking=True)

        # ── Pose flags ────────────────────────────────────────────────────
        index_only       = (index and not middle and not ring and not pinky)
        index_and_middle = (index and middle and not ring and not pinky)

        is_left_pinch  = (d_ti < THRESH_PINCH)
        is_left_release = (d_ti > THRESH_PINCH_RELEASE)
        is_right_pinch = (d_tm < THRESH_PINCH and d_ti > THRESH_PINCH_RELEASE)
        is_right_release = (d_tm > THRESH_PINCH_RELEASE)

        # 3-finger pinch screenshot — strict: thumb + index + middle ALL
        # extended (deliberate "open three" pose), then tips touching, held.
        # Requiring extension prevents false fires when the hand is curled.
        is_3pinch = (
            thumb and index and middle and not ring and not pinky
            and d_ti < THRESH_3PINCH
            and d_tm < THRESH_3PINCH
            and d_im < THRESH_3PINCH
        )

        # ── Priority classification ───────────────────────────────────────

        # 1. SCREENSHOT — sustained 3-finger pinch with cooldown
        if is_3pinch and self.config.gesture_screenshot_enabled:
            if self._3pinch_started_t == 0.0:
                self._3pinch_started_t = now
            held = now - self._3pinch_started_t
            state.hold_progress = min(1.0, held / SCREENSHOT_HOLD_TIME)

            if (not self._screenshot_active
                    and held >= SCREENSHOT_HOLD_TIME
                    and (now - self._last_screenshot_t) >= SCREENSHOT_COOLDOWN):
                self._screenshot_active = True
                self._last_screenshot_t = now
                state.gesture    = GestureType.SCREENSHOT
                state.confidence = 0.95
                self._reset_pinch_state()
                self._reset_volume()
                self._reset_scroll()
                return state
            # waiting for hold or in cooldown — pause cursor
            state.gesture = GestureType.IDLE
            return state
        else:
            self._screenshot_active = False
            self._3pinch_started_t  = 0.0

        # 2. LEFT CLICK / DOUBLE CLICK — thumb+index pinch (frame-confirmed)
        if is_left_pinch and not self._right_pinch_active:
            self._left_pinch_frames += 1

            if (not self._left_pinch_active
                    and self.config.gesture_click_enabled
                    and self._left_pinch_frames >= PINCH_CONFIRM_FRAMES
                    and (now - self._last_click_fire_t) >= MIN_CLICK_INTERVAL):
                self._left_pinch_active = True
                self._last_click_fire_t = now
                # Double click: a second pinch arriving within the window
                if (self.config.gesture_double_click_enabled
                        and (now - self._last_left_click_t) < DOUBLE_CLICK_WINDOW):
                    state.gesture = GestureType.DOUBLE_CLICK
                    self._last_left_click_t = 0.0
                else:
                    state.gesture = GestureType.LEFT_CLICK
                    self._last_left_click_t = now
                state.confidence = 1.0 - d_ti / THRESH_PINCH
                self._reset_volume()
                self._reset_scroll()
                return state
            # Pinch confirmed/held — pause cursor for stability
            state.gesture = GestureType.IDLE
            return state
        elif is_left_release:
            self._left_pinch_active = False
            self._left_pinch_frames = 0

        # 3. RIGHT CLICK — thumb+middle pinch, index NOT pinched
        if is_right_pinch:
            self._right_pinch_frames += 1

            if (not self._right_pinch_active
                    and self.config.gesture_right_click_enabled
                    and self._right_pinch_frames >= PINCH_CONFIRM_FRAMES
                    and (now - self._last_click_fire_t) >= MIN_CLICK_INTERVAL):
                self._right_pinch_active = True
                self._last_click_fire_t = now
                state.gesture    = GestureType.RIGHT_CLICK
                state.confidence = 1.0 - d_tm / THRESH_PINCH
                self._reset_volume()
                self._reset_scroll()
                return state
            state.gesture = GestureType.IDLE
            return state
        elif is_right_release:
            self._right_pinch_active = False
            self._right_pinch_frames = 0

        # 4. SCROLL — index + middle up, vertical hand motion
        if index_and_middle and not is_left_pinch and self.config.gesture_scroll_enabled:
            self._process_scroll(state, ix_tip, md_tip)
            self._reset_volume()
            return state

        # 5. VOLUME — sustained L-pose: thumb + index extended, others curled
        is_l_pose = (thumb and index and not middle and not ring and not pinky
                     and d_ti > THRESH_VOL_MIN_DIST)
        if is_l_pose and self.config.gesture_volume_enabled:
            if self._vol_pose_start is None:
                self._vol_pose_start = now
            held = now - self._vol_pose_start
            if not self._vol_active:
                state.hold_progress = min(1.0, held / VOL_HOLD_TIME)
                if held >= VOL_HOLD_TIME:
                    self._vol_active   = True
                    self._vol_ref_dist = d_ti
            else:
                # Active: emit volume up/down based on distance change,
                # rate-limited so the user can fine-tune.
                if self._vol_ref_dist is None:
                    self._vol_ref_dist = d_ti
                delta = d_ti - self._vol_ref_dist
                interval_ok = (now - self._last_volume_fire_t) >= MIN_VOLUME_INTERVAL
                if delta > THRESH_VOL_STEP and interval_ok:
                    state.gesture    = GestureType.VOLUME_UP
                    state.confidence = 0.9
                    self._vol_ref_dist = d_ti
                    self._last_volume_fire_t = now
                    self._reset_scroll()
                    return state
                elif delta < -THRESH_VOL_STEP and interval_ok:
                    state.gesture    = GestureType.VOLUME_DOWN
                    state.confidence = 0.9
                    self._vol_ref_dist = d_ti
                    self._last_volume_fire_t = now
                    self._reset_scroll()
                    return state
            self._reset_scroll()
            return state
        else:
            self._reset_volume()

        # 6. MOVE — only index finger up
        if index_only and self.config.gesture_move_enabled:
            if jumped:
                # Tracking jumped — emit IDLE so cursor doesn't teleport
                state.gesture = GestureType.IDLE
            else:
                state.gesture    = GestureType.MOVE
                state.confidence = 0.9
            self._reset_scroll()
            return state

        # ── Default fallback ──────────────────────────────────────────────
        state.gesture = GestureType.IDLE
        self._reset_scroll()
        return state

    # ------------------------------------------------------------------
    # Scroll — index + middle up, vertical hand movement

    def _process_scroll(self, state: GestureState,
                        ix: Landmark, md: Landmark) -> None:
        # Centre of the two extended fingertips
        cy = (ix.y + md.y) * 0.5
        cx = (ix.x + md.x) * 0.5

        if self._scroll_ref_y is None:
            self._scroll_ref_y = cy
            self._scroll_ref_x = cx
            self._scroll_ema_y.reset()
            self._scroll_ema_x.reset()
            state.gesture = GestureType.SCROLL
            state.confidence = 0.9
            return   # first frame: no delta, just lock the reference

        # Per-frame raw delta in normalised coords
        delta_y_raw = self._scroll_ref_y - cy
        delta_x_raw = cx - self._scroll_ref_x

        # Dead zone — ignore tiny hand twitches
        if abs(delta_y_raw) < THRESH_SCROLL_DELTA:
            delta_y_raw = 0.0
        if abs(delta_x_raw) < THRESH_SCROLL_DELTA:
            delta_x_raw = 0.0

        raw_dy = delta_y_raw * self.config.scroll_speed * 120
        raw_dx = delta_x_raw * self.config.scroll_speed * 120

        # Slow ref drift so the user can scroll continuously
        self._scroll_ref_y = 0.94 * self._scroll_ref_y + 0.06 * cy
        self._scroll_ref_x = 0.94 * self._scroll_ref_x + 0.06 * cx

        state.gesture        = GestureType.SCROLL
        state.scroll_delta_y = float(self._scroll_ema_y.update(raw_dy))
        state.scroll_delta_x = float(self._scroll_ema_x.update(raw_dx))
        state.confidence     = 0.9

    def _reset_scroll(self) -> None:
        self._scroll_ref_y = None
        self._scroll_ref_x = None

    # ------------------------------------------------------------------
    # Volume / pinch state resets

    def _reset_volume(self) -> None:
        self._vol_pose_start = None
        self._vol_active     = False
        self._vol_ref_dist   = None

    def _reset_pinch_state(self) -> None:
        self._left_pinch_active   = False
        self._left_pinch_frames   = 0
        self._right_pinch_active  = False
        self._right_pinch_frames  = 0
        self._last_left_click_t   = 0.0
        self._last_click_fire_t   = 0.0

    # ------------------------------------------------------------------

    def _reset_transient(self) -> None:
        self._reset_scroll()
        self._reset_volume()
        self._reset_pinch_state()
        self._cursor_oef.reset()
        self._screenshot_active = False
        self._3pinch_started_t  = 0.0
        self._prev_ix_x = None
        self._prev_ix_y = None

    def update_config(self, config: AppConfig) -> None:
        self.config = config
        self._cursor_oef.update_params(
            min_cutoff=config.oef_min_cutoff, beta=config.oef_beta,
        )
        self._scroll_ema_y.alpha = config.scroll_ema_alpha
        self._scroll_ema_x.alpha = config.scroll_ema_alpha
