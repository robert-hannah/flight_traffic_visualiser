from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

BAR_HEIGHT_PX = 26

READOUT_BAR_STYLE_SHEET = """
QWidget#ReadoutBar {
    background-color: rgb(14, 16, 18);
    border-top: 1px solid rgb(48, 52, 56);
    border-bottom: 1px solid rgb(48, 52, 56);
}
QLabel {
    color: rgb(200, 208, 214);
    font-family: Menlo, Consolas, monospace;
    font-size: 11px;
}
"""

# Placeholder for a slot with nothing in it yet. An em dash rather than an empty
# string so the bar's layout does not shift the moment real data arrives.
EMPTY_SLOT_TEXT = "—"


class ReadoutBar(QWidget):
    """A narrow strip of text above or below the render view, in three slots.

    Left, centre and right rather than a free layout, because readouts are read
    by position: a value that moves as its neighbours change length is worse
    than no value. Monospace for the same reason - digits must not jitter.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("ReadoutBar")
        # QWidget only honours a stylesheet background with this attribute set.
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(READOUT_BAR_STYLE_SHEET)
        self.setFixedHeight(BAR_HEIGHT_PX)

        self._left_label = QLabel(EMPTY_SLOT_TEXT)
        self._centre_label = QLabel(EMPTY_SLOT_TEXT)
        self._right_label = QLabel(EMPTY_SLOT_TEXT)
        self._centre_label.setAlignment(Qt.AlignCenter)
        self._right_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)
        # Equal stretch on all three keeps the centre slot centred on the bar
        # rather than on whatever space the other two leave over.
        for label in (self._left_label, self._centre_label, self._right_label):
            layout.addWidget(label, 1)

    def set_left(self, text: str) -> None:
        """Set the left slot's text."""
        self._left_label.setText(text or EMPTY_SLOT_TEXT)

    def set_centre(self, text: str) -> None:
        """Set the centre slot's text."""
        self._centre_label.setText(text or EMPTY_SLOT_TEXT)

    def set_right(self, text: str) -> None:
        """Set the right slot's text."""
        self._right_label.setText(text or EMPTY_SLOT_TEXT)
