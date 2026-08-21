from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QWidget

# Flat, static states only - no transitions, no glow. Hover is a border change
# rather than a fill, so the selected pill stays the only strong element.
PILL_SWITCH_STYLE_SHEET = """
QWidget#PillSwitch {
    background-color: rgb(20, 23, 26);
    border: 1px solid rgb(48, 52, 56);
    border-radius: 4px;
}
QPushButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 4px 10px;
    color: rgb(150, 158, 165);
    font-family: Menlo, Consolas, monospace;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton:hover {
    border: 1px solid rgb(70, 76, 82);
    color: rgb(205, 212, 218);
}
QPushButton:checked {
    background-color: rgb(46, 62, 78);
    border: 1px solid rgb(90, 130, 170);
    color: rgb(225, 235, 245);
}
"""


class PillSwitch(QWidget):
    """A segmented control: one option of several, selected by clicking a pill.

    Emits `selection_changed` only for user clicks. Setting the selection
    programmatically is silent, so a widget reflecting application state cannot
    echo that state back as a fresh command and loop.
    """

    selection_changed = Signal(str)

    def __init__(self, options: Sequence[str] = (), parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("PillSwitch")
        # QWidget only honours a stylesheet background with this attribute set.
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(PILL_SWITCH_STYLE_SHEET)

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(3, 3, 3, 3)
        self._layout.setSpacing(3)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QPushButton] = {}
        self.set_options(options)

    def set_options(self, options: Sequence[str]) -> None:
        """Replace the pills. Any previous selection is dropped."""
        for button in self._buttons.values():
            self._group.removeButton(button)
            self._layout.removeWidget(button)
            button.deleteLater()
        self._buttons.clear()

        for option in options:
            button = QPushButton(option, self)
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            # clicked, not toggled: toggled also fires when the group unchecks the
            # previous pill, and when the selection is set programmatically.
            button.clicked.connect(lambda _checked, name=option: self.selection_changed.emit(name))
            self._group.addButton(button)
            self._layout.addWidget(button)
            self._buttons[option] = button

    def set_selected(self, name: str | None) -> None:
        """Check the named pill without emitting anything."""
        if name is None or name not in self._buttons:
            return
        self._buttons[name].setChecked(True)

    def selected(self) -> str | None:
        """The checked pill's name, or None if nothing is checked."""
        for name, button in self._buttons.items():
            if button.isChecked():
                return name
        return None
