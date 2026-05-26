"""
Control panel — right-side settings and gesture guide panel.

Tabs: Guide · General · Gestures · Advanced
Glass-panel styling with cyan accents.
"""

from __future__ import annotations
from typing import Optional

from PyQt5.QtCore import Qt, QSize, pyqtSignal, pyqtProperty, QEasingCurve, QPropertyAnimation
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette
from PyQt5.QtWidgets import (
    QButtonGroup, QCheckBox, QFrame, QGroupBox, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QSlider, QSizePolicy, QSpacerItem,
    QTabWidget, QVBoxLayout, QWidget,
)

from ..config import AppConfig
from .styles import C, CATEGORY_COLORS, FONT_MONO, FONT_UI, PILL_STYLE, hex_rgba


# ═══════════════════════════════════════════════════════════════════════════════
# Micro-components
# ═══════════════════════════════════════════════════════════════════════════════

class _Divider(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.HLine)
        self.setStyleSheet(f"color:{C['border']}; margin: 4px 0;")
        self.setFixedHeight(1)


class _SectionLabel(QLabel):
    """Section heading — small, muted, gentle tracking. Title case."""

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setStyleSheet(
            f"color:{C['text2']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:11px; font-weight:600;"
            f"letter-spacing:0.4px; padding:16px 0 6px;"
        )


class _ValueLabel(QLabel):
    """Right-aligned numeric readout — SF Mono, primary color, tabular."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setStyleSheet(
            f"color:{C['text']}; background:transparent;"
            f"font-family:{FONT_MONO}; font-size:12px; font-weight:500;"
            f"min-width:42px;"
        )
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)


class _ToggleSwitch(QWidget):
    """Compact custom toggle switch with smooth knob glide animation."""

    toggled = pyqtSignal(bool)

    def __init__(self, checked: bool = False, parent=None):
        super().__init__(parent)
        self._checked = checked
        self._knob_pos: float = 1.0 if checked else 0.0   # 0 = left, 1 = right
        self.setFixedSize(42, 22)
        self.setCursor(Qt.PointingHandCursor)

        # Smooth knob slide animation
        self._anim = QPropertyAnimation(self, b"knob_pos", self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)

    # ── Animatable property ──────────────────────────────────────────────
    def get_knob_pos(self) -> float:
        return self._knob_pos

    def set_knob_pos(self, v: float) -> None:
        self._knob_pos = float(v)
        self.update()

    knob_pos = pyqtProperty(float, fget=get_knob_pos, fset=set_knob_pos)

    # ── Public API ───────────────────────────────────────────────────────
    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, v: bool) -> None:
        if self._checked != v:
            self._checked = v
            self._anim.stop()
            self._anim.setStartValue(self._knob_pos)
            self._anim.setEndValue(1.0 if v else 0.0)
            self._anim.start()
            self.toggled.emit(v)

    def mousePressEvent(self, _):
        self.setChecked(not self._checked)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        r = h // 2

        # Track interpolates from neutral surface3 → accent on transition.
        off  = QColor(C["surface3"])
        on   = QColor(C["cyan"])
        t    = self._knob_pos
        track = QColor(
            int(off.red()   + (on.red()   - off.red())   * t),
            int(off.green() + (on.green() - off.green()) * t),
            int(off.blue()  + (on.blue()  - off.blue())  * t),
        )
        p.setPen(Qt.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(0, 0, w, h, r, r)

        # Round white knob with a faint shadow rim.
        knob_d  = h - 4
        x_min   = 2
        x_max   = w - h + 2
        knob_x  = x_min + (x_max - x_min) * self._knob_pos
        # Shadow rim
        p.setBrush(QColor(0, 0, 0, 40))
        p.drawEllipse(int(knob_x), 3, knob_d, knob_d)
        # Knob
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(int(knob_x), 2, knob_d, knob_d)
        p.end()


def _toggle_row(label: str, checked: bool, tooltip: str = "") -> tuple:
    """Returns (container_widget, toggle_switch)."""
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 5, 0, 5)
    lbl = QLabel(label)
    lbl.setStyleSheet(
        f"color:{C['text']}; background:transparent;"
        f"font-family:{FONT_UI}; font-size:13px; font-weight:400;"
    )
    if tooltip:
        lbl.setToolTip(tooltip)
    tog = _ToggleSwitch(checked)
    lay.addWidget(lbl)
    lay.addStretch()
    lay.addWidget(tog)
    return row, tog


def _slider_row(label: str, min_v: int, max_v: int, init: int,
                scale: float = 1.0, suffix: str = "") -> tuple:
    """Returns (container, slider, value_label)."""
    outer = QWidget()
    lay   = QVBoxLayout(outer)
    lay.setContentsMargins(0, 4, 0, 8)
    lay.setSpacing(6)

    top = QWidget()
    top_lay = QHBoxLayout(top)
    top_lay.setContentsMargins(0, 0, 0, 0)

    lbl = QLabel(label)
    lbl.setStyleSheet(
        f"color:{C['text2']}; background:transparent;"
        f"font-family:{FONT_UI}; font-size:12px; font-weight:400;"
    )
    val = _ValueLabel(f"{init * scale:.1f}{suffix}" if scale != 1.0 else f"{init}{suffix}")

    top_lay.addWidget(lbl)
    top_lay.addWidget(val)

    sl = QSlider(Qt.Horizontal)
    sl.setRange(min_v, max_v)
    sl.setValue(init)

    lay.addWidget(top)
    lay.addWidget(sl)
    return outer, sl, val


def _make_scroll_tab() -> tuple[QScrollArea, QVBoxLayout]:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    sa.setStyleSheet("background:transparent; border:none;")
    inner = QWidget()
    inner.setStyleSheet("background:transparent;")
    lay = QVBoxLayout(inner)
    lay.setContentsMargins(12, 8, 12, 16)
    lay.setSpacing(2)
    sa.setWidget(inner)
    return sa, lay


# ═══════════════════════════════════════════════════════════════════════════════
# Gesture card  (used in the Guide tab)
# ═══════════════════════════════════════════════════════════════════════════════

_GESTURES = [
    # (emoji, name, phase1, phase2, category)
    # ── Core mouse ──
    ("👆", "Cursor Move",   "Only Index finger up",               "Move hand to steer cursor",         "control"),
    ("🤏", "Left Click",    "Index up + Thumb extended",          "Pinch Thumb to Index tip",          "click"),
    ("🤏", "Double Click",  "Pinch once, release, pinch again",   "Two pinches within 0.4 s",          "click"),
    ("👌", "Right Click",   "Middle finger up",                   "Pinch Thumb to Middle tip",         "click"),
    # ── Navigation ──
    ("✌️",  "Scroll",        "Index + Middle fingers up",          "Move hand up / down",               "scroll"),
    # ── Controls ──
    ("🔊", "Volume",        "L-pose: Thumb + Index extended",     "Hold 0.2 s, then spread / close",   "system"),
    # ── Extra ──
    ("📸", "Screenshot",    "3-finger pinch",                     "Thumb + Index + Middle tips meet",  "screenshot"),
]


class _GestureCard(QFrame):
    """Gesture card — clean two-line description with a category accent dot.

    Layout: [accent dot] [name + phase1 + phase2 stacked]
    Card has a subtle 1px hairline + raised surface, no left bar.
    """

    def __init__(self, emoji: str, name: str, phase1: str,
                 phase2: str, category: str, parent=None):
        super().__init__(parent)
        accent = CATEGORY_COLORS.get(category, C["cyan"])

        self.setStyleSheet(f"""
            _GestureCard {{
                background: {C['surface2']};
                border: 1px solid {C['border']};
                border-radius: 6px;
            }}
            _GestureCard:hover {{
                background: {C['surface3']};
            }}
        """)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(12)

        # Category accent dot — small, premium.
        dot_wrap = QWidget()
        dot_wrap.setFixedSize(20, 20)
        dot_lay = QVBoxLayout(dot_wrap)
        dot_lay.setContentsMargins(0, 0, 0, 0)
        dot_lay.setAlignment(Qt.AlignCenter)
        dot = QLabel()
        dot.setFixedSize(8, 8)
        dot.setStyleSheet(
            f"background:{accent}; border-radius:4px;"
        )
        dot_lay.addWidget(dot)
        lay.addWidget(dot_wrap, 0, Qt.AlignTop)

        # Text block: name + two muted lines.
        txt = QWidget()
        txt_lay = QVBoxLayout(txt)
        txt_lay.setContentsMargins(0, 0, 0, 0)
        txt_lay.setSpacing(3)

        name_lbl = QLabel(name)
        name_lbl.setStyleSheet(
            f"color:{C['text']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:13px; font-weight:600;"
            f"letter-spacing:-0.1px;"
        )
        p1_lbl = QLabel(f"Aim · {phase1}")
        p1_lbl.setWordWrap(True)
        p1_lbl.setStyleSheet(
            f"color:{C['text2']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:11px; font-weight:400;"
        )
        p2_lbl = QLabel(f"Do · {phase2}")
        p2_lbl.setWordWrap(True)
        p2_lbl.setStyleSheet(
            f"color:{C['text2']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:11px; font-weight:400;"
        )
        txt_lay.addWidget(name_lbl)
        txt_lay.addWidget(p1_lbl)
        txt_lay.addWidget(p2_lbl)
        lay.addWidget(txt, 1)


# ═══════════════════════════════════════════════════════════════════════════════
# Main control panel
# ═══════════════════════════════════════════════════════════════════════════════

class ControlPanel(QWidget):
    config_changed = pyqtSignal()

    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.config = config

        self.setFixedWidth(380)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.setStyleSheet(
            f"background:{C['bg2']};"
            f"border-left:1px solid {C['border']};"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Panel header ──────────────────────────────────────────────────
        hdr = QWidget()
        hdr.setFixedHeight(56)
        hdr.setStyleSheet(
            f"background:{C['bg2']};"
            f"border-bottom:1px solid {C['border']};"
        )
        hdr_lay = QHBoxLayout(hdr)
        hdr_lay.setContentsMargins(18, 0, 16, 0)

        title = QLabel("Controls")
        title.setStyleSheet(
            f"color:{C['text']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:14px; font-weight:600;"
            f"letter-spacing:-0.1px;"
        )

        # Live gesture indicator — subtle pill with accent text.
        self._gesture_live = QLabel("Idle")
        self._gesture_live.setAlignment(Qt.AlignCenter)
        self._gesture_live.setStyleSheet(
            f"color:{C['text2']}; background:{C['surface2']};"
            f"border:1px solid {C['border']}; border-radius:6px;"
            f"font-family:{FONT_UI}; font-size:12px; font-weight:500;"
            f"padding:4px 12px;"
        )

        # Tracking dot — driven by set_tracking().
        dot = QLabel("●")
        dot.setObjectName("status_dot")
        dot.setStyleSheet(
            f"color:{C['text3']}; background:transparent; font-size:10px;"
        )

        hdr_lay.addWidget(title)
        hdr_lay.addStretch()
        hdr_lay.addWidget(self._gesture_live)
        hdr_lay.addSpacing(8)
        hdr_lay.addWidget(dot)
        root.addWidget(hdr)

        self._status_dot = dot

        # ── Tabs (use global QSS — no per-widget override) ────────────────
        tabs = QTabWidget()
        tabs.setDocumentMode(True)

        tabs.addTab(self._build_guide_tab(),    "Guide")
        tabs.addTab(self._build_general_tab(),  "Settings")
        tabs.addTab(self._build_gesture_tab(),  "Gestures")
        tabs.addTab(self._build_advanced_tab(), "Advanced")
        root.addWidget(tabs, 1)

    # ── Guide tab ─────────────────────────────────────────────────────────

    def _build_guide_tab(self) -> QWidget:
        sa, lay = _make_scroll_tab()

        # Section: Core mouse (Move, Left, Double, Right)
        lay.addWidget(_SectionLabel("Core Mouse"))
        for row in _GESTURES[:4]:
            lay.addWidget(_GestureCard(*row))
            lay.addSpacing(4)

        # Section: Navigation (Scroll)
        lay.addWidget(_SectionLabel("Navigation"))
        for row in _GESTURES[4:5]:
            lay.addWidget(_GestureCard(*row))
            lay.addSpacing(4)

        # Section: Controls (Volume)
        lay.addWidget(_SectionLabel("Controls"))
        for row in _GESTURES[5:6]:
            lay.addWidget(_GestureCard(*row))
            lay.addSpacing(4)

        # Section: Extra (Screenshot)
        lay.addWidget(_SectionLabel("Extra"))
        for row in _GESTURES[6:]:
            lay.addWidget(_GestureCard(*row))
            lay.addSpacing(4)

        lay.addStretch()

        # Tip footer — quietly informative, no decoration.
        tip = QLabel(
            "Index to move · Pinch to click · Two fingers to scroll · L-pose for volume"
        )
        tip.setWordWrap(True)
        tip.setAlignment(Qt.AlignCenter)
        tip.setStyleSheet(
            f"color:{C['text3']}; background:transparent;"
            f"font-family:{FONT_UI}; font-size:11px; font-weight:400;"
            f"padding:12px 6px; margin-top:4px;"
        )
        lay.addWidget(tip)
        return sa

    # ── Settings tab ──────────────────────────────────────────────────────

    def _build_general_tab(self) -> QWidget:
        sa, lay = _make_scroll_tab()

        # Mode selector
        lay.addWidget(_SectionLabel("Mode"))
        mode_row = QWidget()
        mode_lay = QHBoxLayout(mode_row)
        mode_lay.setContentsMargins(0, 0, 0, 0)
        mode_lay.setSpacing(6)

        self._btn_precision = QPushButton("Precision")
        self._btn_normal    = QPushButton("Normal")
        self._btn_fast      = QPushButton("Fast")
        self._mode_group    = QButtonGroup(self)

        for btn in (self._btn_precision, self._btn_normal, self._btn_fast):
            btn.setCheckable(True)
            btn.setFixedHeight(32)
            btn.setStyleSheet(PILL_STYLE)
            self._mode_group.addButton(btn)
            mode_lay.addWidget(btn)

        cur = self.config.mode
        if cur == "precision":  self._btn_precision.setChecked(True)
        elif cur == "fast":     self._btn_fast.setChecked(True)
        else:                   self._btn_normal.setChecked(True)

        self._btn_precision.clicked.connect(lambda: self._set_mode("precision"))
        self._btn_normal.clicked.connect(   lambda: self._set_mode("normal"))
        self._btn_fast.clicked.connect(     lambda: self._set_mode("fast"))
        lay.addWidget(mode_row)

        # Cursor mode
        lay.addWidget(_SectionLabel("Cursor Mode"))
        cmode_row = QWidget()
        cmode_lay = QHBoxLayout(cmode_row)
        cmode_lay.setContentsMargins(0, 0, 0, 0)
        cmode_lay.setSpacing(6)

        self._btn_trackpad = QPushButton("Trackpad")
        self._btn_absolute = QPushButton("Absolute")
        self._cursor_mode_grp = QButtonGroup(self)

        for btn in (self._btn_trackpad, self._btn_absolute):
            btn.setCheckable(True)
            btn.setFixedHeight(32)
            btn.setStyleSheet(PILL_STYLE)
            self._cursor_mode_grp.addButton(btn)
            cmode_lay.addWidget(btn)

        if self.config.cursor_mode == "absolute":
            self._btn_absolute.setChecked(True)
        else:
            self._btn_trackpad.setChecked(True)

        self._btn_trackpad.clicked.connect(lambda: self._set_cursor_mode("trackpad"))
        self._btn_absolute.clicked.connect(lambda: self._set_cursor_mode("absolute"))
        lay.addWidget(cmode_row)

        # Cursor
        lay.addWidget(_SectionLabel("Cursor"))

        w, self._sl_speed, self._lbl_speed = _slider_row(
            "Speed", 10, 80, int(self.config.cursor_speed * 10), scale=0.1)
        self._sl_speed.valueChanged.connect(self._on_speed)
        lay.addWidget(w)

        w, self._sl_accel, self._lbl_accel = _slider_row(
            "Acceleration", 10, 30, int(self.config.acceleration * 10), scale=0.1)
        self._sl_accel.valueChanged.connect(self._on_accel)
        lay.addWidget(w)

        w, self._sl_dz, self._lbl_dz = _slider_row(
            "Dead Zone", 1, 30, int(self.config.dead_zone * 1000))
        self._sl_dz.valueChanged.connect(self._on_dz)
        lay.addWidget(w)

        # Absolute mode settings
        lay.addWidget(_SectionLabel("Absolute Mode"))

        w, self._sl_abs_smooth, self._lbl_abs_smooth = _slider_row(
            "Smoothing (1=instant, 12=very smooth)", 1, 12,
            self.config.absolute_smoothing)
        self._lbl_abs_smooth.setText(str(self.config.absolute_smoothing))
        self._sl_abs_smooth.valueChanged.connect(self._on_abs_smooth)
        lay.addWidget(w)

        w, self._sl_abs_margin, self._lbl_abs_margin = _slider_row(
            "Active zone margin", 5, 35,
            int(self.config.absolute_margin_x * 100), suffix="%")
        self._lbl_abs_margin.setText(f"{int(self.config.absolute_margin_x * 100)}%")
        self._sl_abs_margin.valueChanged.connect(self._on_abs_margin)
        lay.addWidget(w)

        # Smoothing
        lay.addWidget(_SectionLabel("Smoothing"))

        w, self._sl_cutoff, self._lbl_cutoff = _slider_row(
            "Min Cutoff (rest stability)", 5, 50,
            int(self.config.oef_min_cutoff * 10), scale=0.1)
        self._sl_cutoff.valueChanged.connect(self._on_cutoff)
        lay.addWidget(w)

        w, self._sl_beta, self._lbl_beta = _slider_row(
            "Beta (speed response)", 5, 80,
            int(self.config.oef_beta * 10), scale=0.1)
        self._sl_beta.valueChanged.connect(self._on_beta)
        lay.addWidget(w)

        lay.addStretch()
        return sa

    # ── Gestures tab ──────────────────────────────────────────────────────

    def _build_gesture_tab(self) -> QWidget:
        sa, lay = _make_scroll_tab()

        lay.addWidget(_SectionLabel("Enable Gestures"))

        gestures = [
            ("Cursor Move (Index up)",        "gesture_move_enabled"),
            ("Left Click (Thumb+Index)",      "gesture_click_enabled"),
            ("Double Click (Rapid pinch)",    "gesture_double_click_enabled"),
            ("Right Click (Thumb+Middle)",    "gesture_right_click_enabled"),
            ("Scroll (Index+Middle up)",      "gesture_scroll_enabled"),
            ("Volume (L-pose distance)",      "gesture_volume_enabled"),
            ("Screenshot (3-finger pinch)",   "gesture_screenshot_enabled"),
        ]
        self._gesture_toggles: dict[str, _ToggleSwitch] = {}
        for label, attr in gestures:
            row, tog = _toggle_row(label, getattr(self.config, attr))
            tog.toggled.connect(self._on_gesture_toggle)
            self._gesture_toggles[attr] = tog
            lay.addWidget(row)

        lay.addWidget(_SectionLabel("Sensitivity"))

        w, self._sl_pinch, self._lbl_pinch = _slider_row(
            "Click threshold (pinch distance × 1000)",
            20, 100, int(self.config.pinch_click_threshold * 1000))
        self._lbl_pinch.setText(str(int(self.config.pinch_click_threshold * 1000)))
        self._sl_pinch.valueChanged.connect(self._on_pinch)
        lay.addWidget(w)

        w, self._sl_hold, self._lbl_hold = _slider_row(
            "Hold time (ms)", 0, 500,
            int(self.config.gesture_hold_time * 1000), suffix=" ms")
        self._lbl_hold.setText(f"{int(self.config.gesture_hold_time * 1000)} ms")
        self._sl_hold.valueChanged.connect(self._on_hold)
        lay.addWidget(w)

        w, self._sl_scroll_spd, self._lbl_scroll_spd = _slider_row(
            "Scroll speed", 10, 150, int(self.config.scroll_speed * 10), scale=0.1)
        self._sl_scroll_spd.valueChanged.connect(self._on_scroll_spd)
        lay.addWidget(w)

        lay.addStretch()
        return sa

    # ── Advanced tab ──────────────────────────────────────────────────────

    def _build_advanced_tab(self) -> QWidget:
        sa, lay = _make_scroll_tab()

        lay.addWidget(_SectionLabel("Bounding Box"))

        w, self._sl_pad, self._lbl_pad = _slider_row(
            "Padding", 5, 60, int(self.config.bbox_padding * 100), suffix="%")
        self._lbl_pad.setText(f"{int(self.config.bbox_padding*100)}%")
        self._sl_pad.valueChanged.connect(self._on_pad)
        lay.addWidget(w)

        lay.addWidget(_SectionLabel("Detection"))

        w, self._sl_conf, self._lbl_conf = _slider_row(
            "Min confidence", 40, 99,
            int(self.config.min_detection_confidence * 100), suffix="%")
        self._lbl_conf.setText(f"{int(self.config.min_detection_confidence*100)}%")
        self._sl_conf.valueChanged.connect(self._on_conf)
        lay.addWidget(w)

        lay.addWidget(_SectionLabel("Display"))

        self._display_toggles: dict[str, _ToggleSwitch] = {}
        display = [
            ("Show hand skeleton",  "show_skeleton"),
            ("Show bounding box",   "show_bbox"),
            ("Show FPS / latency",  "show_fps"),
            ("Show screen info",    "show_screen_info"),
        ]
        for label, attr in display:
            row, tog = _toggle_row(label, getattr(self.config, attr))
            tog.toggled.connect(self._on_display_toggle)
            self._display_toggles[attr] = tog
            lay.addWidget(row)

        lay.addWidget(_SectionLabel("Performance"))

        w, self._sl_skip, self._lbl_skip = _slider_row(
            "Process every N frames", 1, 4,
            self.config.process_every_n_frames)
        self._lbl_skip.setText(str(self.config.process_every_n_frames))
        self._sl_skip.valueChanged.connect(self._on_skip)
        lay.addWidget(w)

        lay.addStretch()
        return sa

    # ── Status dot (called from main window) ──────────────────────────────

    def set_tracking(self, tracking: bool) -> None:
        color = C["green"] if tracking else C["text3"]
        self._status_dot.setStyleSheet(
            f"color:{color}; background:transparent; font-size:10px;"
        )

    def set_gesture(self, label: str) -> None:
        # Title-case feels editorial; matches the rest of the chrome.
        self._gesture_live.setText(label)

    # ── Slot handlers ─────────────────────────────────────────────────────

    def _emit(self):
        self.config_changed.emit()

    def _set_cursor_mode(self, mode: str):
        self.config.cursor_mode = mode
        self._emit()

    def _on_abs_smooth(self, v):
        self.config.absolute_smoothing = v
        self._lbl_abs_smooth.setText(str(v))
        self._emit()

    def _on_abs_margin(self, v):
        self.config.absolute_margin_x = v / 100
        self.config.absolute_margin_y = v / 100
        self._lbl_abs_margin.setText(f"{v}%")
        self._emit()

    def _set_mode(self, mode: str):
        self.config.mode = mode
        self.config.apply_mode()
        for sl, attr, scale in [
            (self._sl_speed,  "cursor_speed",   10),
            (self._sl_cutoff, "oef_min_cutoff", 10),
            (self._sl_beta,   "oef_beta",       10),
        ]:
            sl.blockSignals(True)
            sl.setValue(int(getattr(self.config, attr) * scale))
            sl.blockSignals(False)
        self._lbl_speed.setText(f"{self.config.cursor_speed:.1f}")
        self._lbl_cutoff.setText(f"{self.config.oef_min_cutoff:.1f}")
        self._lbl_beta.setText(f"{self.config.oef_beta:.1f}")
        self._emit()

    def _on_speed(self, v): self.config.cursor_speed = v/10; self._lbl_speed.setText(f"{v/10:.1f}"); self._emit()
    def _on_accel(self, v): self.config.acceleration = v/10; self._lbl_accel.setText(f"{v/10:.1f}"); self._emit()
    def _on_dz(self, v):    self.config.dead_zone = v/1000; self._lbl_dz.setText(str(v)); self._emit()
    def _on_cutoff(self, v): self.config.oef_min_cutoff = v/10; self._lbl_cutoff.setText(f"{v/10:.1f}"); self._emit()
    def _on_beta(self, v):  self.config.oef_beta = v/10; self._lbl_beta.setText(f"{v/10:.1f}"); self._emit()

    def _on_gesture_toggle(self):
        for attr, tog in self._gesture_toggles.items():
            setattr(self.config, attr, tog.isChecked())
        self._emit()

    def _on_pinch(self, v): self.config.pinch_click_threshold = v/1000; self._lbl_pinch.setText(str(v)); self._emit()
    def _on_hold(self, v):  self.config.gesture_hold_time = v/1000; self._lbl_hold.setText(f"{v} ms"); self._emit()
    def _on_scroll_spd(self, v): self.config.scroll_speed = v/10; self._lbl_scroll_spd.setText(f"{v/10:.1f}"); self._emit()
    def _on_pad(self, v):   self.config.bbox_padding = v/100; self._lbl_pad.setText(f"{v}%"); self._emit()
    def _on_conf(self, v):  self.config.min_detection_confidence = v/100; self._lbl_conf.setText(f"{v}%"); self._emit()
    def _on_skip(self, v):  self.config.process_every_n_frames = v; self._lbl_skip.setText(str(v)); self._emit()

    def _on_display_toggle(self):
        for attr, tog in self._display_toggles.items():
            setattr(self.config, attr, tog.isChecked())
        self._emit()
