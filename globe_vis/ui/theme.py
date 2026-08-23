from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

# THE ONLY PLACE COLOURS ARE WRITTEN DOWN.
#
# Every widget draws itself from these through the one stylesheet below, so
# changing the accent is one edit rather than a search across the panels. A
# widget that hardcodes a colour has quietly opted out of the theme; there is a
# test that fails when one does.
BACKGROUND = "#0d0f11"      # the window and its docks
SURFACE = "#14171a"         # panels, bars, inputs
SURFACE_RAISED = "#1c2126"  # hover, headers, the render-view chrome
BORDER = "#2b3137"          # hairlines, and the only line weight used
TEXT = "#e2e8ee"            # values, list entries, anything read closely
TEXT_DIM = "#7e868d"        # captions and field names
DISABLED = "#4a5158"

# Amber, matching the traffic symbols exactly. One accent, and it always means
# the same thing: this is the live thing you are looking at. Using it for
# ordinary chrome would stop it meaning anything.
ACCENT = "#ffb040"
ACCENT_FILL = "#3a2c17"     # selection background, the accent at low weight

# A condensed sans and a monospace would be bundled for an airgapped target;
# until the licensed files are in the repo these stacks degrade to whatever the
# platform has. Monospace is not decoration - it stops digits jittering as they
# change.
MONO_FAMILY = "Menlo, Consolas, 'DejaVu Sans Mono', monospace"
DATA_FONT_SIZE_PX = 11
CAPTION_FONT_SIZE_PX = 10


def _dark_palette() -> QPalette:
    """A dark palette for Fusion to theme every widget from.

    The palette does the work a stylesheet should not: scrollbars, tooltips,
    headers, dock separators - all the widgets nobody remembers to style, and
    the ones that look broken on exactly one platform when missed.
    """
    palette = QPalette()
    for role, colour in (
        (QPalette.Window, BACKGROUND),
        (QPalette.Base, SURFACE),
        (QPalette.AlternateBase, SURFACE_RAISED),
        (QPalette.Button, SURFACE),
        (QPalette.ToolTipBase, SURFACE_RAISED),
        (QPalette.WindowText, TEXT),
        (QPalette.Text, TEXT),
        (QPalette.ButtonText, TEXT),
        (QPalette.ToolTipText, TEXT),
        (QPalette.BrightText, ACCENT),
        (QPalette.Highlight, ACCENT_FILL),
        (QPalette.HighlightedText, ACCENT),
        (QPalette.PlaceholderText, TEXT_DIM),
    ):
        palette.setColor(role, QColor(colour))

    for group in (QPalette.Disabled,):
        for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
            palette.setColor(group, role, QColor(DISABLED))
    return palette


def _stylesheet() -> str:
    """Targeted overrides on top of the palette, built from the tokens above.

    Decoration only - borders, padding, the selected states. Fusion is still
    painting every widget underneath, so nothing here has to redraw a control
    from scratch or own its dropdown, its popup frame and its item delegate.
    """
    return f"""
    QMainWindow, QDockWidget {{ background-color: {BACKGROUND}; }}

    QDockWidget::title {{
        background-color: {SURFACE};
        border-bottom: 1px solid {BORDER};
        padding: 5px 8px;
        color: {TEXT_DIM};
        font-family: {MONO_FAMILY};
        font-size: {CAPTION_FONT_SIZE_PX}px;
        letter-spacing: 2px;
    }}

    /* Section captions and field names, against values and list entries. */
    QLabel[role="caption"], QLabel[role="field"] {{
        color: {TEXT_DIM};
        font-family: {MONO_FAMILY};
        font-size: {CAPTION_FONT_SIZE_PX}px;
        letter-spacing: 2px;
    }}
    QLabel[role="value"], QLabel[role="readout"] {{
        color: {TEXT};
        font-family: {MONO_FAMILY};
        font-size: {DATA_FONT_SIZE_PX}px;
    }}
    QLabel[role="body"] {{ color: {TEXT}; font-size: {DATA_FONT_SIZE_PX}px; }}

    /* The page tabs. No accent on the selected one: the accent means "this is
       the focused aircraft", and a tab is not an aircraft. Raised surface and
       full-strength text carry the selection instead.

       The strip runs the full width of the window, above the docks, so the tabs
       hold the same place whichever page is showing and whether or not the docks
       are there. */
    QWidget#TabHeader {{
        background-color: {BACKGROUND};
        border-bottom: 1px solid {BORDER};
    }}
    QTabBar::tab {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-bottom: none;
        border-top-left-radius: 3px;
        border-top-right-radius: 3px;
        margin-right: 2px;
        padding: 5px 14px;
        color: {TEXT_DIM};
        font-family: {MONO_FAMILY};
        font-size: {CAPTION_FONT_SIZE_PX}px;
        letter-spacing: 2px;
    }}
    QTabBar::tab:hover {{ color: {TEXT}; }}
    QTabBar::tab:selected {{ background-color: {SURFACE_RAISED}; color: {TEXT}; }}

    /* Regions on the data page, empty until they have something to show. */
    QFrame#BlankPanel {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 3px;
    }}

    /* The narrow strips above and below the render view. */
    QWidget#ReadoutBar {{
        background-color: {SURFACE};
        border-top: 1px solid {BORDER};
        border-bottom: 1px solid {BORDER};
    }}

    /* The summary that follows the cursor over the render view. */
    QWidget#HoverCard {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 3px;
    }}
    /* Text, not the accent: the accent means "this is the focused aircraft", and
       hovering one must not look like having selected it. */
    QWidget#HoverCard QLabel[role="title"] {{
        color: {TEXT};
        font-family: {MONO_FAMILY};
        font-size: {DATA_FONT_SIZE_PX}px;
        letter-spacing: 2px;
    }}

    /* Segmented switches: one option of several, no motion. */
    QWidget#PillSwitch {{
        background-color: {BACKGROUND};
        border: 1px solid {BORDER};
        border-radius: 4px;
    }}
    QWidget#PillSwitch QPushButton {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 3px;
        padding: 4px 10px;
        color: {TEXT_DIM};
        font-family: {MONO_FAMILY};
        font-size: {DATA_FONT_SIZE_PX}px;
        letter-spacing: 1px;
    }}
    QWidget#PillSwitch QPushButton:hover {{ border-color: {BORDER}; color: {TEXT}; }}
    QWidget#PillSwitch QPushButton:checked {{
        background-color: {ACCENT_FILL};
        border-color: {ACCENT};
        color: {ACCENT};
    }}

    /* The aircraft list. */
    QTableWidget {{
        background-color: {SURFACE};
        alternate-background-color: {SURFACE};
        border: 1px solid {BORDER};
        color: {TEXT};
        font-family: {MONO_FAMILY};
        font-size: {DATA_FONT_SIZE_PX}px;
        selection-background-color: {ACCENT_FILL};
        selection-color: {ACCENT};
    }}
    QTableWidget::item {{ padding: 3px 4px; border: none; }}
    QHeaderView::section {{
        background-color: {SURFACE_RAISED};
        border: none;
        border-bottom: 1px solid {BORDER};
        padding: 4px;
        color: {TEXT_DIM};
        font-family: {MONO_FAMILY};
        font-size: {CAPTION_FONT_SIZE_PX}px;
        letter-spacing: 1px;
    }}

    QCheckBox {{
        color: {TEXT};
        font-family: {MONO_FAMILY};
        font-size: {DATA_FONT_SIZE_PX}px;
        spacing: 7px;
    }}
    QCheckBox::indicator {{
        width: 11px; height: 11px;
        border: 1px solid {BORDER};
        border-radius: 2px;
        background-color: {BACKGROUND};
    }}
    QCheckBox::indicator:checked {{ background-color: {ACCENT}; border-color: {ACCENT}; }}
    """


def apply_base_style(application: QApplication) -> None:
    """Theme the application. Call before any widget exists.

    Fusion first, then a palette, then a stylesheet - in that order and for that
    reason. Fusion is Qt's own cross-platform style engine, so a palette on it
    themes every widget consistently. A stylesheet-first approach disables native
    painting for whatever it touches and hands you responsibility for the rest:
    style a combo box and you now own its dropdown arrow, its popup frame and its
    item delegate, and missing one looks broken on exactly one platform.
    """
    application.setStyle("Fusion")
    application.setPalette(_dark_palette())
    application.setStyleSheet(_stylesheet())
