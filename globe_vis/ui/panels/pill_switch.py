from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QWidget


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
