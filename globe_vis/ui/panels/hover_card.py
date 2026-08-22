from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from globe_vis.ui.panels.telemetry_view import TelemetryView

# Gap between the cursor and the nearest corner of the card, so the card never
# covers the aircraft it is describing.
CURSOR_OFFSET_PX = (18, 16)

CARD_MARGIN_PX = 8


class HoverCard(QWidget):
    """A small floating summary of whatever aircraft the cursor is over.

    WHY A TOP-LEVEL WINDOW RATHER THAN A CHILD OF THE RENDER VIEW
        The render view is a native GL surface. Ordinary child widgets are not
        reliably composited over one, and the failure is platform-specific - it
        looks fine on the machine it was written on. A Qt.ToolTip window is
        always drawn above, takes no focus, and is click-through, so hovering
        never gets between the cursor and the aircraft under it.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.ToolTip | Qt.FramelessWindowHint)
        self.setObjectName("HoverCard")
        # Needed for a bare QWidget to paint the background and border the
        # stylesheet gives it.
        self.setAttribute(Qt.WA_StyledBackground, True)
        # Show without stealing focus from the window, and let clicks through.
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            CARD_MARGIN_PX, CARD_MARGIN_PX, CARD_MARGIN_PX, CARD_MARGIN_PX
        )
        layout.setSpacing(4)

        self.title = QLabel("", self)
        self.title.setProperty("role", "title")
        self.rows = TelemetryView(self)
        layout.addWidget(self.title)
        layout.addWidget(self.rows)

    def show_for(
        self, title: str, rows: list[tuple[str, str]], cursor: QPoint, bounds: QRect
    ) -> None:
        """Show this summary beside the cursor, kept inside `bounds`."""
        self.title.setText(title)
        self.rows.set_rows(rows)
        # Size to the new text before deciding where it fits.
        self.adjustSize()
        self.move(self._position_beside(cursor, bounds))
        self.show()

    def _position_beside(self, cursor: QPoint, bounds: QRect) -> QPoint:
        """Below-right of the cursor, flipping to stay inside the bounds.

        Flipped rather than clamped: a card pinned against an edge sits on top of
        the aircraft that was hovered to summon it.
        """
        offset_x, offset_y = CURSOR_OFFSET_PX
        x = cursor.x() + offset_x
        y = cursor.y() + offset_y
        if x + self.width() > bounds.right():
            x = cursor.x() - offset_x - self.width()
        if y + self.height() > bounds.bottom():
            y = cursor.y() - offset_y - self.height()
        return QPoint(x, y)
