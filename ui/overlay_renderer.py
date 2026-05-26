"""
OpenCV-based overlay renderer.

Draws the visual HUD directly onto a BGR numpy frame so the entire
composited image can be pushed to Qt as a single QImage — faster than
layering multiple QPainter operations on top of a QPixmap.

Layers (bottom → top):
  1. Bounding box (rounded-corner rect + corner accents)
  2. Hand skeleton (connections + joints)
  3. Screenshot hold ring
  4. Gesture label badge
  5. Status circle  (top-right)
  6. FPS / latency  (top-left)
"""

from __future__ import annotations
import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from ..bounding_box_tracker import BoundingBox
from ..config import AppConfig
from ..gesture_recognizer import GESTURE_LABELS, GestureState, GestureType
from ..hand_tracker import HandData


# ── Colour table ──────────────────────────────────────────────────────────────

_C = {
    "green":    (118, 230,   0),    # #00E676 BGR
    "yellow":   ( 64, 215, 255),    # #FFD740 BGR
    "red":      (108,  65, 255),    # #ff416c BGR
    "blue":     (255, 210,   0),    # #00d2ff BGR (cyan accent)
    "white":    (255, 255, 255),
    "black":    (  0,   0,   0),
    "bg":       ( 46,  26,  26),    # #1a1a2e BGR
    "bbox_ok":  (255, 210,   0),    # cyan accent BGR
    "bbox_off": (120, 110, 100),
}


def _alpha_blend(frame: np.ndarray, overlay: np.ndarray, alpha: float) -> None:
    """In-place alpha blend overlay onto frame."""
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _draw_rounded_rect(img: np.ndarray, x1: int, y1: int,
                        x2: int, y2: int, r: int,
                        color: Tuple[int,int,int],
                        thickness: int = 2) -> None:
    """Draw a rounded rectangle using lines and arcs."""
    r = min(r, (x2-x1)//2, (y2-y1)//2)
    lw = thickness

    # Straight sides
    cv2.line(img, (x1+r, y1), (x2-r, y1), color, lw, cv2.LINE_AA)
    cv2.line(img, (x1+r, y2), (x2-r, y2), color, lw, cv2.LINE_AA)
    cv2.line(img, (x1, y1+r), (x1, y2-r), color, lw, cv2.LINE_AA)
    cv2.line(img, (x2, y1+r), (x2, y2-r), color, lw, cv2.LINE_AA)

    # Corners
    cv2.ellipse(img, (x1+r, y1+r), (r, r), 180,  0, 90, color, lw, cv2.LINE_AA)
    cv2.ellipse(img, (x2-r, y1+r), (r, r), 270,  0, 90, color, lw, cv2.LINE_AA)
    cv2.ellipse(img, (x1+r, y2-r), (r, r),  90,  0, 90, color, lw, cv2.LINE_AA)
    cv2.ellipse(img, (x2-r, y2-r), (r, r),   0,  0, 90, color, lw, cv2.LINE_AA)


def _draw_corner_accents(img: np.ndarray, x1: int, y1: int,
                          x2: int, y2: int, size: int,
                          color: Tuple[int,int,int],
                          thickness: int = 3) -> None:
    """Draw L-shaped corner accents for a more modern look."""
    s = size
    t = thickness
    # Top-left
    cv2.line(img, (x1, y1+s), (x1, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1+s, y1), color, t, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2-s, y1), (x2, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1+s), color, t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2-s), (x1, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1+s, y2), color, t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2-s, y2), (x2, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y2-s), (x2, y2), color, t, cv2.LINE_AA)


def _put_text_with_bg(img: np.ndarray, text: str, x: int, y: int,
                       font_scale: float = 0.55, thickness: int = 1,
                       text_color: Tuple = (255,255,255),
                       bg_color: Tuple  = (13, 13, 26),
                       alpha: float = 0.75,
                       padding: int = 6) -> None:
    """Draw text over a semi-transparent rounded badge."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    bx1 = x - padding
    by1 = y - th - padding
    bx2 = x + tw + padding
    by2 = y + baseline + padding

    # Clamp to frame
    h, w = img.shape[:2]
    bx1 = max(0, bx1); by1 = max(0, by1)
    bx2 = min(w-1, bx2); by2 = min(h-1, by2)

    # ROI-only blend instead of full-frame copy
    roi = img[by1:by2, bx1:bx2]
    roi_overlay = roi.copy()
    cv2.rectangle(roi_overlay, (0, 0), (bx2-bx1, by2-by1), bg_color, -1)
    cv2.addWeighted(roi_overlay, alpha, roi, 1.0-alpha, 0, roi)
    img[by1:by2, bx1:bx2] = roi
    cv2.putText(img, text, (x, y), font, font_scale, text_color,
                thickness, cv2.LINE_AA)


# ─────────────────────────── Renderer class ──────────────────────────────────

class OverlayRenderer:
    """Stateful renderer — call render() each frame."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._gesture_label_alpha = 0.0      # fade in/out for gesture badge
        self._last_gesture = GestureType.IDLE
        self._gesture_label_ts: float = 0.0

        # Screen resolution (cached for overlay display)
        try:
            import pyautogui
            self._screen_w, self._screen_h = pyautogui.size()
        except Exception:
            self._screen_w, self._screen_h = 0, 0

    # ------------------------------------------------------------------

    def render(self, frame: np.ndarray,
               hand: Optional[HandData],
               bbox: BoundingBox,
               gesture: GestureState,
               fps: float,
               latency_ms: float) -> np.ndarray:
        """
        Composite all HUD elements onto *frame* (BGR, HWC).
        Returns the same array (modified in-place).
        """
        h, w = frame.shape[:2]
        now  = time.monotonic()

        # 1. Bounding box
        if self.config.show_bbox and bbox.is_valid():
            self._draw_bbox(frame, bbox, gesture.is_tracking, w, h)

        # 2. Hand skeleton
        if self.config.show_skeleton and hand is not None:
            self._draw_skeleton(frame, hand, w, h)

        # 3. Screenshot hold ring
        if gesture.hold_progress > 0.02 and gesture.gesture != GestureType.LEFT_CLICK:
            self._draw_hold_ring(frame, hand, gesture.hold_progress, w, h)

        # 4. Gesture label badge
        if gesture.gesture != self._last_gesture:
            self._gesture_label_ts = now
            self._last_gesture = gesture.gesture

        age = now - self._gesture_label_ts
        if age < 2.0 and gesture.gesture not in (GestureType.IDLE, GestureType.MOVE):
            alpha = min(1.0, (2.0 - age) * 1.5)
            self._draw_gesture_badge(frame, gesture, alpha, w, h)

        # 5. Active zone overlay (absolute cursor mode)
        if self.config.cursor_mode == "absolute":
            self._draw_active_zone(frame, w, h)

        # 6. Status indicator + FPS/latency
        if self.config.show_fps:
            self._draw_hud(frame, gesture.is_tracking, fps, latency_ms, w, h)

        return frame

    # ------------------------------------------------------------------
    # Layer helpers

    def _draw_bbox(self, frame: np.ndarray, bbox: BoundingBox,
                   tracking: bool, w: int, h: int) -> None:
        x1, y1, x2, y2 = bbox.to_pixel(w, h)
        color  = _C["bbox_ok"] if tracking else _C["bbox_off"]
        # Animated pulse: brightness varies slightly
        t = time.monotonic()
        pulse = 0.85 + 0.15 * math.sin(t * 4.0)
        color = tuple(int(c * pulse) for c in color)

        # Dim filled background for depth — ROI-only blend
        rx1 = max(0, x1); ry1 = max(0, y1)
        rx2 = min(w, x2); ry2 = min(h, y2)
        if rx2 > rx1 and ry2 > ry1:
            roi = frame[ry1:ry2, rx1:rx2]
            roi_overlay = roi.copy()
            cv2.rectangle(roi_overlay, (0, 0), (rx2-rx1, ry2-ry1), color, -1)
            cv2.addWeighted(roi_overlay, 0.06, roi, 0.94, 0, roi)
            frame[ry1:ry2, rx1:rx2] = roi

        # Rounded border
        _draw_rounded_rect(frame, x1, y1, x2, y2, r=12,
                           color=color, thickness=2)

        # Corner accents (brighter)
        accent = tuple(min(255, int(c * 1.4)) for c in color)
        _draw_corner_accents(frame, x1, y1, x2, y2, size=20,
                             color=accent, thickness=3)

    def _draw_skeleton(self, frame: np.ndarray, hand: HandData,
                        w: int, h: int) -> None:
        from ..hand_tracker import HAND_CONNECTIONS
        connections = HAND_CONNECTIONS

        for start_i, end_i in connections:
            a = hand.landmarks[start_i]
            b = hand.landmarks[end_i]
            pt1 = (int(a.x * w), int(a.y * h))
            pt2 = (int(b.x * w), int(b.y * h))
            cv2.line(frame, pt1, pt2, _C["blue"], 2, cv2.LINE_AA)

        for idx, lm in enumerate(hand.landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)
            is_tip = idx in (4, 8, 12, 16, 20)
            r = 5 if is_tip else 3
            c = _C["green"] if is_tip else _C["blue"]
            cv2.circle(frame, (cx, cy), r, c, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), r, _C["white"], 1, cv2.LINE_AA)

        # ── Index fingertip highlight ─────────────────────────────────────
        # Draw a prominent red dot at the index tip (landmark 8) so the user
        # can always see what's being tracked, even when the finger is folded.
        # Also draw a smaller red ring at the cursor reference point
        # (TIP+PIP blend at 0.65/0.35) — the actual point driving the cursor.
        ix_tip = hand.landmarks[8]
        ix_pip = hand.landmarks[6]
        tx = int(ix_tip.x * w)
        ty = int(ix_tip.y * h)
        # Filled red dot with white outline
        cv2.circle(frame, (tx, ty), 9, (255, 255, 255), -1, cv2.LINE_AA)  # halo
        cv2.circle(frame, (tx, ty), 7, (60, 60, 230),    -1, cv2.LINE_AA)  # red core
        cv2.circle(frame, (tx, ty), 7, (255, 255, 255),  1,  cv2.LINE_AA)  # outline

        # Cursor anchor (what actually drives the mouse) — smaller red ring
        ax = int((0.65 * ix_tip.x + 0.35 * ix_pip.x) * w)
        ay = int((0.65 * ix_tip.y + 0.35 * ix_pip.y) * h)
        cv2.circle(frame, (ax, ay), 5, (60, 60, 230), 2, cv2.LINE_AA)

    def _draw_hold_ring(self, frame: np.ndarray,
                         hand: Optional[HandData],
                         progress: float, w: int, h: int) -> None:
        if hand is None:
            cx, cy = w // 2, h // 2
        else:
            tip = hand.landmarks[8]
            cx, cy = int(tip.x * w), int(tip.y * h)

        angle = int(progress * 360)
        cv2.ellipse(frame, (cx, cy), (22, 22), -90, 0, angle,
                    _C["yellow"], 3, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (22, 22), -90, 0, 360,
                    _C["bbox_off"], 1, cv2.LINE_AA)

    def _draw_gesture_badge(self, frame: np.ndarray,
                             gesture: GestureState, alpha: float,
                             w: int, h: int) -> None:
        label = GESTURE_LABELS.get(gesture.gesture, "")
        if not label:
            return

        # Colour by gesture category
        if gesture.gesture in (GestureType.LEFT_CLICK, GestureType.RIGHT_CLICK,
                                GestureType.DOUBLE_CLICK):
            col = _C["green"]
        elif gesture.gesture == GestureType.SCROLL:
            col = _C["blue"]
        elif gesture.gesture in (GestureType.VOLUME_UP, GestureType.VOLUME_DOWN):
            col = _C["yellow"]
        elif gesture.gesture == GestureType.SCREENSHOT:
            col = _C["red"]
        else:
            col = _C["white"]

        font       = cv2.FONT_HERSHEY_SIMPLEX
        scale      = 0.70
        thickness  = 2
        (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)

        bx = (w - tw) // 2
        by = h - 60

        # Semi-transparent background pill — ROI-only blend
        pad = 10
        fh, fw = frame.shape[:2]
        px1 = max(0, bx - pad); py1 = max(0, by - th - pad)
        px2 = min(fw, bx + tw + pad); py2 = min(fh, by + pad)
        if px2 > px1 and py2 > py1:
            roi = frame[py1:py2, px1:px2]
            roi_ov = roi.copy()
            cv2.rectangle(roi_ov, (0, 0), (px2-px1, py2-py1), _C["bg"], -1)
            a = alpha * 0.80
            cv2.addWeighted(roi_ov, a, roi, 1.0 - a, 0, roi)
            frame[py1:py2, px1:px2] = roi

        # Text
        a_col = tuple(int(c * alpha) for c in col)
        cv2.putText(frame, label, (bx, by), font, scale, a_col, thickness, cv2.LINE_AA)

    def _draw_active_zone(self, frame: np.ndarray, w: int, h: int) -> None:
        """Draw the active zone rectangle for absolute cursor mode."""
        mx = self.config.absolute_margin_x
        my = self.config.absolute_margin_y
        x1 = int(mx * w)
        y1 = int(my * h)
        x2 = int((1.0 - mx) * w)
        y2 = int((1.0 - my) * h)

        # Semi-transparent orange border
        color = (0, 180, 255)   # orange in BGR
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        _put_text_with_bg(frame, "Active Zone", x1 + 6, y1 - 6,
                          font_scale=0.45, text_color=color, alpha=0.6)

    def _draw_hud(self, frame: np.ndarray, tracking: bool,
                  fps: float, latency_ms: float, w: int, h: int) -> None:
        # Status circle
        status_color = _C["green"] if tracking else _C["red"]
        cx, cy = w - 24, 24
        cv2.circle(frame, (cx, cy), 9, status_color, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 9, _C["white"], 1, cv2.LINE_AA)

        # FPS
        _put_text_with_bg(frame, f"{fps:.0f} FPS", 10, 24,
                          font_scale=0.55, text_color=_C["green"])
        # Latency
        lat_color = _C["green"] if latency_ms < 20 else (
            _C["yellow"] if latency_ms < 50 else _C["red"]
        )
        _put_text_with_bg(frame, f"{latency_ms:.1f} ms", 10, 50,
                          font_scale=0.48, text_color=lat_color)

        # Screen resolution + cursor mode
        if self.config.show_screen_info and self._screen_w > 0:
            mode_tag = "ABS" if self.config.cursor_mode == "absolute" else "REL"
            info = f"{self._screen_w}x{self._screen_h}  [{mode_tag}]"
            _put_text_with_bg(frame, info, w - 180, h - 14,
                              font_scale=0.42, text_color=(180, 180, 180),
                              alpha=0.5)
