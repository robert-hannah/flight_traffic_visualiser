from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget

# Enough that an empty box still reads as a deliberate region rather than a gap,
# and that a tall one is visibly taller than a wide one is high.
MINIMUM_SIZE_PX = (140, 90)


class BlankPanel(QFrame):
    """A captioned empty box, holding a place on the data page.

    Nothing but a caption for now. It exists so the page's proportions can be
    settled before there is anything to put in them - which is the part that is
    awkward to change later, once each region has contents arguing for its own
    size.

    `body` is a real widget, not a bare layout, for two reasons: content needs
    something to parent to, and an empty layout reports a maximum height of zero
    - so it cannot take the space its stretch factor asks for, and the caption
    absorbs the slack and floats in the middle of the box instead.
    """

    def __init__(self, caption: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("BlankPanel")
        self.setMinimumSize(*MINIMUM_SIZE_PX)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        self.caption = QLabel(caption, self)
        self.caption.setProperty("role", "caption")
        self.caption.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout.addWidget(self.caption)

        self.body = QWidget(self)
        self.body.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.body, 1)
