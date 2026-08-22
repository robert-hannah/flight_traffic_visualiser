from __future__ import annotations

from typing import NamedTuple

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QVBoxLayout, QWidget


class Layer(NamedTuple):
    """One drawable layer, as the panel needs to know it.

    `name` is the identity the command layer routes on and must not be edited to
    read better; `caption` is what the checkbox says and can say anything.
    """

    name: str
    caption: str
    shortcut: str
    starts_drawn: bool


# Every layer the panel offers, so it and the keyboard never disagree about what
# exists. Adding one here is the whole change on this side; the window maps the
# name to its command.
LAYERS = (
    Layer("GRATICULE", "GRATICULE (15°)", "G", True),
    Layer("MINOR GRID", "MINOR GRID (1°)", "M", False),
    Layer("TRAFFIC", "TRAFFIC", "T", True),
    Layer("TRAILS", "TRAILS", "R", True),
)


class LayerToggles(QWidget):
    """A checkbox per drawable layer.

    Emits `layer_toggled` only for user clicks; reflecting the application's
    state back is silent, so a checkbox cannot re-issue the command that set it.
    """

    layer_toggled = Signal(str, bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self._boxes: dict[str, QCheckBox] = {}
        for layer in LAYERS:
            box = QCheckBox(f"{layer.caption}   ({layer.shortcut})", self)
            box.setChecked(layer.starts_drawn)
            box.clicked.connect(
                lambda checked, name=layer.name: self.layer_toggled.emit(name, checked)
            )
            layout.addWidget(box)
            self._boxes[layer.name] = box

    def set_states(self, states: dict[str, bool]) -> None:
        """Reflect which layers are drawn, without emitting anything.

        `clicked` rather than `stateChanged` is what makes this silent: the
        former fires for user action only.
        """
        for name, checked in states.items():
            box = self._boxes.get(name)
            if box is not None and box.isChecked() != checked:
                box.setChecked(checked)
