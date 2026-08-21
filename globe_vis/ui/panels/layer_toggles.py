from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QVBoxLayout, QWidget

# Layer name and the key that also toggles it, so the panel and the keyboard
# never disagree about what exists.
LAYER_SHORTCUTS = (("GRATICULE", "G"), ("TRAFFIC", "T"), ("TRAILS", "R"))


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
        for name, shortcut in LAYER_SHORTCUTS:
            box = QCheckBox(f"{name}   ({shortcut})", self)
            box.setChecked(True)
            box.clicked.connect(
                lambda checked, layer=name: self.layer_toggled.emit(layer, checked)
            )
            layout.addWidget(box)
            self._boxes[name] = box

    def set_states(self, states: dict[str, bool]) -> None:
        """Reflect which layers are drawn, without emitting anything.

        `clicked` rather than `stateChanged` is what makes this silent: the
        former fires for user action only.
        """
        for name, checked in states.items():
            box = self._boxes.get(name)
            if box is not None and box.isChecked() != checked:
                box.setChecked(checked)
