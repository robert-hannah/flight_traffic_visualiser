from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

SIDE_PANEL_STYLE_SHEET = """
QLabel[role="caption"] {
    color: rgb(126, 134, 141);
    font-family: Menlo, Consolas, monospace;
    font-size: 10px;
    letter-spacing: 2px;
}
QLabel[role="body"] {
    color: rgb(190, 198, 205);
    font-size: 11px;
}
"""


class SidePanel(QWidget):
    """A dock's contents: captioned sections stacked from the top.

    Sections rather than a free layout so every panel reads the same way, and so
    the panels step can add lists and readouts without relaying anything out.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet(SIDE_PANEL_STYLE_SHEET)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(10, 10, 10, 10)
        self._layout.setSpacing(6)
        # Permanent trailing stretch keeps sections packed at the top; new ones
        # are inserted in front of it.
        self._layout.addStretch(1)

    def add_section(self, caption: str, widget: QWidget) -> None:
        """Append a captioned widget above the trailing stretch."""
        caption_label = QLabel(caption, self)
        caption_label.setProperty("role", "caption")
        self._layout.insertWidget(self._layout.count() - 1, caption_label)
        self._layout.insertWidget(self._layout.count() - 1, widget)

    def add_placeholder(self, text: str) -> QLabel:
        """Append body text for a section not built yet, and return it."""
        label = QLabel(text, self)
        label.setProperty("role", "body")
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._layout.insertWidget(self._layout.count() - 1, label)
        return label
