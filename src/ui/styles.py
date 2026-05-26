"""
Pro Utility design system for Virtual Trackpad.

Reference vibe: Linear / Raycast / Logitech Options+ / Final Cut Pro viewer.
Quietly premium — neutral charcoal surfaces, single signal-blue accent,
semantic colors used only on data, hairline borders, Inter typography,
SF Mono for numerics. No gradients on chrome, no animated backgrounds.

Public API (C dict, CATEGORY_COLORS, PILL_STYLE, GLASS*, build_stylesheet,
hex_rgba) is preserved so callers don't need to change.
"""

from __future__ import annotations

# ── Font stacks ──────────────────────────────────────────────────────────────

FONT_UI   = '"Inter", "SF Pro Display", "Segoe UI", -apple-system, sans-serif'
FONT_MONO = '"SF Mono", "JetBrains Mono", "Menlo", "Monaco", "Consolas", monospace'


# ── Design tokens ────────────────────────────────────────────────────────────

C = {
    # Backgrounds — warm-neutral dark, not pure black
    "bg":           "#0E1116",   # app shell
    "bg2":          "#15181E",   # panel surface
    "bg3":          "#1B1F27",   # raised card

    # Solid surfaces (used by QPainter widgets)
    "surface":      "#15181E",
    "surface2":     "#1B1F27",
    "surface3":     "#232830",   # hover / active row
    "hover":        "#1B1F27",

    # Primary signal accent (single cobalt — used sparingly)
    "cyan":         "#4F8CFF",
    "blue":         "#4F8CFF",
    "pink":         "#7C5BFF",   # secondary indigo (used very rarely)

    # Status (semantic only)
    "green":        "#3DD68C",
    "yellow":       "#FFB454",
    "red":          "#F56565",
    "purple":       "#8B5CF6",

    # Text — three-step hierarchy
    "text":         "#E6E8EB",   # primary
    "text2":        "#9BA1AB",   # muted
    "text3":        "#5C6370",   # disabled / hint

    # Hairline borders
    "border":       "#232830",
    "border2":      "#1B1F27",
}

# Category accent colours used by gesture cards (kept stable).
CATEGORY_COLORS = {
    "control":    C["cyan"],
    "click":      C["green"],
    "scroll":     C["purple"],
    "system":     C["yellow"],
    "screenshot": C["red"],
}

# Tighter radii — ~6px reads as SaaS-pro, not bubbly.
RADIUS   = "6px"
RADIUS_S = "4px"
RADIUS_L = "8px"

# "Glass" rgba names retained for compat — values are now opaque surfaces.
GLASS          = "#15181E"
GLASS_MED      = "#1B1F27"
GLASS_HEAVY    = "#1B1F27"
GLASS_BORDER   = "#232830"
GLASS_BORDER_L = "#1B1F27"


def hex_rgba(hex_color: str, alpha: int) -> str:
    """Convert '#rrggbb' + alpha (0-255) to 'rgba(r,g,b,a)' for Qt stylesheets."""
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2],16)}, {int(h[2:4],16)}, {int(h[4:6],16)}, {alpha})"


# ── Reusable segmented-control button (mode pills) ───────────────────────────
# Three-state pills connected as a segmented control. Squared 6px corners,
# muted body, accent fill on active state.

PILL_STYLE = f"""
    QPushButton {{
        background: #15181E;
        border: 1px solid #232830;
        border-radius: 6px;
        padding: 0 14px;
        min-height: 28px;
        color: #9BA1AB;
        font-family: {FONT_UI};
        font-size: 12px; font-weight: 500;
        letter-spacing: 0px;
    }}
    QPushButton:checked {{
        background: #4F8CFF;
        border-color: #4F8CFF;
        color: #0E1116;
        font-weight: 600;
    }}
    QPushButton:hover:!checked {{
        background: #1B1F27;
        border-color: #2C3340;
        color: #E6E8EB;
    }}
    QPushButton:pressed {{
        background: #232830;
    }}
"""


# ── Full Qt stylesheet ──────────────────────────────────────────────────────

def build_stylesheet(dark: bool = True) -> str:
    accent  = C["cyan"]
    text    = C["text"]
    text2   = C["text2"]
    text3   = C["text3"]
    border  = C["border"]

    return f"""
/* ════════════════════════════════════════════════════
   GLOBAL  —  Pro Utility (Linear / Raycast / Options+)
════════════════════════════════════════════════════ */
QWidget {{
    background: transparent;
    color: {text};
    font-family: {FONT_UI};
    font-size: 13px;
    outline: none;
}}
QMainWindow {{
    background: {C["bg"]};
}}

/* ════════════════════════════════════════════════════
   SCROLLBAR — thin, hidden until hover
════════════════════════════════════════════════════ */
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 4px 2px 4px 0;
}}
QScrollBar::handle:vertical {{
    background: rgba(155, 161, 171, 50);
    border-radius: 3px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{ background: rgba(155, 161, 171, 110); }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}

/* ════════════════════════════════════════════════════
   GROUPBOX — section container
════════════════════════════════════════════════════ */
QGroupBox {{
    background: {C["surface2"]};
    border: 1px solid {border};
    border-radius: {RADIUS};
    margin-top: 14px;
    padding: 14px 14px 12px 14px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: {text2};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.4px;
}}

/* ════════════════════════════════════════════════════
   LABELS
════════════════════════════════════════════════════ */
QLabel {{ background: transparent; }}

/* ════════════════════════════════════════════════════
   SLIDER — thin track, accent fill, round handle
════════════════════════════════════════════════════ */
QSlider::groove:horizontal {{
    height: 4px;
    background: {C["surface3"]};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {accent};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: #FFFFFF;
    border: none;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: #FFFFFF;
    width: 16px; height: 16px; margin: -6px 0;
    border-radius: 8px;
}}
QSlider::handle:horizontal:pressed {{
    background: {accent};
}}

/* ════════════════════════════════════════════════════
   CHECKBOX
════════════════════════════════════════════════════ */
QCheckBox {{ spacing: 8px; color: {text}; font-family: {FONT_UI}; }}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border-radius: 4px;
    border: 1px solid {C["surface3"]};
    background: {C["surface2"]};
}}
QCheckBox::indicator:checked {{
    background: {accent};
    border-color: {accent};
}}

/* ════════════════════════════════════════════════════
   PUSHBUTTON — default secondary; primary uses inline styles
════════════════════════════════════════════════════ */
QPushButton {{
    background: {C["surface2"]};
    border: 1px solid {border};
    border-radius: {RADIUS};
    padding: 7px 16px;
    min-height: 28px;
    color: {text};
    font-family: {FONT_UI};
    font-weight: 500;
    font-size: 12px;
    letter-spacing: 0px;
}}
QPushButton:hover {{
    background: {C["surface3"]};
    border-color: #2C3340;
}}
QPushButton:pressed {{
    background: {C["surface3"]};
    color: {text};
}}
QPushButton:checked {{
    background: {accent};
    border-color: {accent};
    color: {C["bg"]};
    font-weight: 600;
}}

/* ════════════════════════════════════════════════════
   TABS — clean underline accent
════════════════════════════════════════════════════ */
QTabWidget::pane {{
    border: none;
    background: transparent;
}}
QTabBar {{
    background: transparent;
}}
QTabBar::tab {{
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 9px 14px;
    color: {text2};
    font-family: {FONT_UI};
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 0px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    color: {text};
    border-bottom: 2px solid {accent};
}}
QTabBar::tab:hover:!selected {{ color: {text}; }}

/* ════════════════════════════════════════════════════
   TABLE
════════════════════════════════════════════════════ */
QTableWidget {{
    background: transparent;
    alternate-background-color: {C["surface2"]};
    border: none;
    color: {text};
    gridline-color: transparent;
    selection-background-color: transparent;
    font-family: {FONT_UI};
}}
QHeaderView::section {{
    background: {C["surface2"]};
    color: {text2};
    font-family: {FONT_UI};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.4px;
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid {border};
}}
QTableWidget::item {{ padding: 5px 8px; border: none; }}
QTableWidget::item:selected {{ background: {C["surface3"]}; }}

/* ════════════════════════════════════════════════════
   STATUS BAR
════════════════════════════════════════════════════ */
QStatusBar {{
    background: {C["bg2"]};
    border-top: 1px solid {border};
    color: {text2};
    font-family: {FONT_UI};
    font-size: 12px;
    padding: 0 4px;
}}
QStatusBar::item {{ border: none; }}

/* ════════════════════════════════════════════════════
   SPLITTER
════════════════════════════════════════════════════ */
QSplitter::handle {{
    background: {border};
    width: 1px;
}}

/* ════════════════════════════════════════════════════
   TOOLTIPS
════════════════════════════════════════════════════ */
QToolTip {{
    background: {C["bg3"]};
    color: {text};
    border: 1px solid {border};
    border-radius: {RADIUS_S};
    padding: 5px 8px;
    font-family: {FONT_UI};
    font-size: 12px;
}}
"""
