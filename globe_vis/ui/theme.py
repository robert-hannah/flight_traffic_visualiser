from __future__ import annotations

from PySide6.QtWidgets import QApplication


def apply_base_style(application: QApplication) -> None:
    """Put the application on Fusion, which every later theming step builds on.

    Fusion is Qt's own cross-platform style engine, so a palette set on it themes
    scrollbars, tooltips, headers and dock separators consistently - the widgets
    a stylesheet-first approach silently misses. Must be called before any widget
    exists, hence its own function called first thing at startup.

    The dark palette, QSS and bundled fonts land in the theming step; this is
    deliberately just the base.
    """
    application.setStyle("Fusion")
