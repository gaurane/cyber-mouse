"""
Cursor controller — translates GestureState into OS mouse/keyboard events.

v2: Two-phase gesture model.
  - LEFT_CLICK / RIGHT_CLICK are single press+release clicks
  - DRAG holds the left button while active, releases on exit
  - One-shot system actions: close tab, mute, show desktop, force quit, etc.
"""

from __future__ import annotations

import math
import platform
import time
from typing import Optional, Tuple

import numpy as np

from .config import AppConfig
from .filters import EMAFilter
from .gesture_recognizer import GestureState, GestureType

_PLATFORM = platform.system()   # "Darwin" | "Linux" | "Windows"

# ── Backend detection ─────────────────────────────────────────────────────────

try:
    from pynput.mouse    import Button, Controller as _MouseCtrl
    from pynput.keyboard import Key,    Controller as _KbCtrl
    _HAS_PYNPUT = True
except ImportError:
    _HAS_PYNPUT = False

try:
    import pyautogui as _pag
    _pag.FAILSAFE = False
    _pag.PAUSE    = 0
    _HAS_PAG = True
except ImportError:
    _HAS_PAG = False


# ─────────────────────────────── Controller ──────────────────────────────────

class CursorController:

    def __init__(self, config: AppConfig):
        self.config = config

        # Screen size
        if _HAS_PAG:
            self._sw, self._sh = _pag.size()
        elif _HAS_PYNPUT:
            try:
                import Quartz
                self._sw = int(Quartz.CGDisplayPixelsWide(Quartz.CGMainDisplayID()))
                self._sh = int(Quartz.CGDisplayPixelsHigh(Quartz.CGMainDisplayID()))
            except Exception:
                self._sw, self._sh = 1920, 1080
        else:
            self._sw, self._sh = 1920, 1080

        # pynput controllers
        if _HAS_PYNPUT:
            self._mouse = _MouseCtrl()
            self._kb    = _KbCtrl()

        # Drag button state (separate from single clicks)
        self._drag_btn_down = False

        # Delta-based cursor tracking (trackpad mode)
        self._last_tip_x: Optional[float] = None
        self._last_tip_y: Optional[float] = None
        self._last_t: float = 0.0
        self._tracking_lost_at: float = 0.0
        # Within this window after tracking loss, treat the next valid frame as
        # continuation rather than a fresh "finger down on trackpad". Prevents
        # micro-stutters when MediaPipe drops a single frame.
        self._GRACE_SECONDS: float = 0.18

        # Internal cursor position (visible cursor)
        self._cx: Optional[float] = None
        self._cy: Optional[float] = None

        # Smoothing target: cursor exponentially chases this each frame
        self._tx: Optional[float] = None
        self._ty: Optional[float] = None
        self._cursor_smooth_alpha = 0.30   # 0=instant, 1=glacial. Lower = snappier.

        # Absolute mode: smoothened previous position
        self._abs_prev_x: float = 0.0
        self._abs_prev_y: float = 0.0
        self._abs_initialized: bool = False

        # Scroll accumulator
        self._scroll_acc_y = 0.0
        self._scroll_acc_x = 0.0

        # Dedup
        self._prev_gesture = GestureType.IDLE

    # ─────────────────────────────────────────────────────────────────────

    def process(self, state: GestureState) -> None:
        now = time.time()

        if not state.is_tracking:
            # Don't immediately reset trackpad delta state — give a short
            # grace window so a single dropped frame doesn't cause stutter.
            if self._tracking_lost_at == 0.0:
                self._tracking_lost_at = now
            if now - self._tracking_lost_at > self._GRACE_SECONDS:
                self._release_all()
            return
        else:
            self._tracking_lost_at = 0.0

        gesture = state.gesture
        is_new  = (gesture != self._prev_gesture)

        # ── Cursor movement (MOVE only) ──────────────────────────────────
        if gesture == GestureType.MOVE:
            if self.config.cursor_mode == "absolute":
                self._move_cursor_absolute(state.cursor_x, state.cursor_y)
            else:
                self._move_cursor(state.cursor_x, state.cursor_y, now)
        else:
            # Non-MOVE gesture (folded index, click, scroll, etc.):
            # forget the last delta reference so the next MOVE frame
            # re-establishes its baseline instead of teleporting from the
            # stale pre-fold position. Sync the smoothing target to the
            # current visible cursor so it doesn't snap back either.
            self._last_tip_x = None
            self._last_tip_y = None
            if self._cx is not None:
                self._tx, self._ty = self._cx, self._cy

        # ── Single-click / one-shot actions (fire once on transition) ────
        if is_new:
            if gesture == GestureType.LEFT_CLICK:
                self._snap_to_target()
                self._click(left=True)
            elif gesture == GestureType.DOUBLE_CLICK:
                self._snap_to_target()
                self._double_click()
            elif gesture == GestureType.RIGHT_CLICK:
                self._snap_to_target()
                self._click(left=False)
            elif gesture == GestureType.VOLUME_UP:
                self._volume(up=True)
            elif gesture == GestureType.VOLUME_DOWN:
                self._volume(up=False)
            elif gesture == GestureType.SCREENSHOT:
                self._screenshot()

        # Volume can re-fire while gesture is held; allow repeated emits
        if not is_new and gesture == GestureType.VOLUME_UP:
            self._volume(up=True)
        elif not is_new and gesture == GestureType.VOLUME_DOWN:
            self._volume(up=False)

        # ── Continuous actions ────────────────────────────────────────────
        if gesture == GestureType.SCROLL:
            self._do_scroll(state.scroll_delta_y, state.scroll_delta_x)

        self._prev_gesture = gesture

    # ─────────────────────────── Cursor helpers ───────────────────────────

    def _move_cursor(self, tip_x: float, tip_y: float, now: float) -> None:
        # Initialize cursor + target on first frame
        if self._cx is None:
            try:
                pos = self._mouse.position if _HAS_PYNPUT else (self._sw // 2, self._sh // 2)
                self._cx, self._cy = float(pos[0]), float(pos[1])
            except Exception:
                self._cx, self._cy = self._sw / 2.0, self._sh / 2.0
            self._tx, self._ty = self._cx, self._cy

        if self._last_tip_x is None:
            self._last_tip_x = tip_x
            self._last_tip_y = tip_y
            self._last_t = now
            return

        dt = max(now - self._last_t, 1e-3)
        dx = tip_x - self._last_tip_x
        dy = tip_y - self._last_tip_y
        self._last_tip_x = tip_x
        self._last_tip_y = tip_y
        self._last_t = now

        dist = math.hypot(dx, dy)
        if dist >= self.config.dead_zone:
            # Apple-like acceleration curve
            velocity = dist / dt
            ACCEL_LO = 0.30
            ACCEL_HI = 2.50
            accel_max = max(1.0, self.config.acceleration)
            if velocity <= ACCEL_LO:
                boost = 1.0
            elif velocity >= ACCEL_HI:
                boost = accel_max
            else:
                t = (velocity - ACCEL_LO) / (ACCEL_HI - ACCEL_LO)
                boost = 1.0 + t * (accel_max - 1.0)

            spd   = self.config.cursor_speed * boost
            dx_px = dx * self._sw * spd
            dy_px = dy * self._sh * spd

            # Target accumulates the raw movement (clamped to screen)
            self._tx = max(0.0, min(float(self._sw - 1), self._tx + dx_px))
            self._ty = max(0.0, min(float(self._sh - 1), self._ty + dy_px))

        # Visible cursor exponentially glides toward the target every frame.
        # Even when dead-zone skips delta accumulation, the cursor still
        # finishes catching up to the previous target, eliminating step-jitter.
        a = 1.0 - self._cursor_smooth_alpha   # higher a = catches up faster
        self._cx += (self._tx - self._cx) * a
        self._cy += (self._ty - self._cy) * a

        # Snap to integer pixels for the OS event
        self._set_position(int(self._cx), int(self._cy))

    def _snap_to_target(self) -> None:
        """Eliminate smoothing lag — collapse the visible cursor onto the
        target position immediately so the next OS event lands exactly where
        the user pointed (critical for clicks at small UI targets like the
        macOS Dock)."""
        if self._cx is None or self._tx is None:
            return
        self._cx = self._tx
        self._cy = self._ty
        self._set_position(int(self._cx), int(self._cy))

    def _move_cursor_absolute(self, tip_x: float, tip_y: float) -> None:
        """Map hand position directly to screen coordinates (absolute mode).

        Hand position within the active zone (margins trimmed) maps linearly
        to the full screen, with exponential smoothing to reduce jitter.
        """
        mx = self.config.absolute_margin_x
        my = self.config.absolute_margin_y

        # Clamp tip inside active zone, then map [margin, 1-margin] → [0, screen]
        clamped_x = max(mx, min(1.0 - mx, tip_x))
        clamped_y = max(my, min(1.0 - my, tip_y))

        raw_x = (clamped_x - mx) / max(1.0 - 2 * mx, 0.01) * self._sw
        raw_y = (clamped_y - my) / max(1.0 - 2 * my, 0.01) * self._sh

        sm = max(1, self.config.absolute_smoothing)

        if not self._abs_initialized:
            self._abs_prev_x = raw_x
            self._abs_prev_y = raw_y
            self._abs_initialized = True

        # Smoothing: inch toward target  →  new = old + (target - old) / smoothing
        self._abs_prev_x += (raw_x - self._abs_prev_x) / sm
        self._abs_prev_y += (raw_y - self._abs_prev_y) / sm

        nx = max(0.0, min(float(self._sw - 1), self._abs_prev_x))
        ny = max(0.0, min(float(self._sh - 1), self._abs_prev_y))
        self._set_position(int(nx), int(ny))

    def _double_click(self) -> None:
        if _HAS_PYNPUT:
            from pynput.mouse import Button
            self._mouse.click(Button.left, 2)
        elif _HAS_PAG:
            _pag.doubleClick()

    # ─────────────────────────── OS primitives ────────────────────────────

    def _set_position(self, x: int, y: int) -> None:
        if _HAS_PYNPUT:
            self._mouse.position = (x, y)
        elif _HAS_PAG:
            _pag.moveTo(x, y, _pause=False)

    def _click(self, left: bool) -> None:
        if _HAS_PYNPUT:
            self._mouse.click(Button.left if left else Button.right)
        elif _HAS_PAG:
            _pag.click(button="left" if left else "right")

    def _btn_press(self, left: bool) -> None:
        if _HAS_PYNPUT:
            self._mouse.press(Button.left if left else Button.right)
        elif _HAS_PAG:
            _pag.mouseDown(button="left" if left else "right")

    def _btn_release(self, left: bool) -> None:
        if _HAS_PYNPUT:
            self._mouse.release(Button.left if left else Button.right)
        elif _HAS_PAG:
            _pag.mouseUp(button="left" if left else "right")

    def _do_scroll(self, dy: float, dx: float) -> None:
        self._scroll_acc_y += dy
        self._scroll_acc_x += dx
        lines_y = int(self._scroll_acc_y / 12.0)
        lines_x = int(self._scroll_acc_x / 12.0)
        if lines_y or lines_x:
            if _HAS_PYNPUT:
                self._mouse.scroll(lines_x, lines_y)
            elif _HAS_PAG and lines_y:
                _pag.scroll(lines_y)
            self._scroll_acc_y -= lines_y * 12.0
            self._scroll_acc_x -= lines_x * 12.0

    def _do_zoom(self, delta: float) -> None:
        if not _HAS_PYNPUT:
            return
        mod  = Key.cmd if _PLATFORM == "Darwin" else Key.ctrl
        char = "=" if delta > 0 else "-"
        with self._kb.pressed(mod):
            self._kb.press(char)
            self._kb.release(char)

    def _release_all(self) -> None:
        if self._drag_btn_down:
            self._drag_btn_down = False
            self._btn_release(left=True)
        self._last_tip_x = None
        self._last_tip_y = None
        # Sync target to current cursor so the next move starts from where
        # the cursor actually is (no snap-back to a stale target).
        if self._cx is not None:
            self._tx, self._ty = self._cx, self._cy
        self._abs_initialized = False
        self._tracking_lost_at = 0.0

    # ─────────────────────────── System actions ───────────────────────────

    def _hotkey(self, *keys: object) -> None:
        if _HAS_PYNPUT:
            pressed = []
            try:
                for k in keys:
                    self._kb.press(k)
                    pressed.append(k)
            finally:
                for k in reversed(pressed):
                    self._kb.release(k)
        elif _HAS_PAG:
            _pag.hotkey(*[str(k) for k in keys])

    def _screenshot(self) -> None:
        if _PLATFORM == "Darwin":
            self._hotkey(Key.cmd, Key.shift, "3")
        else:
            self._hotkey(Key.print_screen)

    def _close_tab(self) -> None:
        m = Key.cmd if _PLATFORM == "Darwin" else Key.ctrl
        if _HAS_PYNPUT:
            with self._kb.pressed(m):
                self._kb.press("w")
                self._kb.release("w")
        elif _HAS_PAG:
            _pag.hotkey("command" if _PLATFORM == "Darwin" else "ctrl", "w")

    def _tab(self, forward: bool) -> None:
        if _HAS_PYNPUT:
            if forward:
                with self._kb.pressed(Key.ctrl):
                    self._kb.press(Key.tab)
                    self._kb.release(Key.tab)
            else:
                with self._kb.pressed(Key.ctrl, Key.shift):
                    self._kb.press(Key.tab)
                    self._kb.release(Key.tab)
        elif _HAS_PAG:
            if forward:
                _pag.hotkey("ctrl", "tab")
            else:
                _pag.hotkey("ctrl", "shift", "tab")

    def _mute(self) -> None:
        if _HAS_PYNPUT:
            try:
                self._kb.press(Key.media_volume_mute)
                self._kb.release(Key.media_volume_mute)
            except Exception:
                pass

    def _volume(self, up: bool) -> None:
        if _HAS_PYNPUT:
            try:
                k = Key.media_volume_up if up else Key.media_volume_down
                self._kb.press(k)
                self._kb.release(k)
            except Exception:
                pass

    def _show_desktop(self) -> None:
        if _PLATFORM == "Darwin":
            self._hotkey(Key.cmd, Key.f3)
        elif _PLATFORM == "Windows":
            self._hotkey(Key.cmd, "d")
        else:
            self._hotkey(Key.ctrl, Key.alt, "d")

    def _force_quit(self) -> None:
        if _PLATFORM == "Darwin":
            self._hotkey(Key.cmd, "q")
        else:
            self._hotkey(Key.alt, Key.f4)

    # ─────────────────────────────────────────────────────────────────────

    def update_config(self, config: AppConfig) -> None:
        self.config = config
