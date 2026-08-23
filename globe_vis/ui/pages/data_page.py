from __future__ import annotations

from typing import NamedTuple

from PySide6.QtWidgets import QGridLayout, QWidget

from globe_vis.ui.pages.blank_panel import BlankPanel


class PanelSpec(NamedTuple):
    """Where one panel sits in the grid.

    `name` is both the caption's subject and the key the page is indexed by, so
    a caller reaches a region by the name it reads on screen.
    """

    name: str
    row: int
    column: int
    row_span: int = 1
    column_span: int = 1


# The whole layout, in one place. A four-column grid: the outer columns carry the
# tall regions, the middle two the wide ones, and the full-width strips top and
# bottom. Adding or resizing a region is an edit here and nothing else.
PANELS = (
    PanelSpec("ALPHA", row=0, column=0, column_span=4),
    PanelSpec("BRAVO", row=1, column=0, row_span=2),
    PanelSpec("CHARLIE", row=1, column=1, column_span=2),
    PanelSpec("DELTA", row=1, column=3, row_span=2),
    PanelSpec("ECHO", row=2, column=1),
    PanelSpec("FOXTROT", row=2, column=2),
    PanelSpec("GOLF", row=3, column=0, column_span=4),
)

# Rows that stretch when the window grows, against rows that keep to their
# contents. The full-width strips stay strips; the middle band takes the slack,
# or every region ends up the same height and "wide" and "tall" stop meaning
# anything.
ROW_STRETCH = (0, 3, 3, 0)

CAPTION_TEMPLATE = "BLANK WIDGET {name}"


class DataPage(QWidget):
    """The second tab: a grid of regions waiting for content.

    Deliberately knows nothing about the application state. It is a layout, and
    the panels are empty, so there is nothing here to keep in step with anything
    - which is also why the window does not have to notify it.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("DataPage")

        layout = QGridLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        #: Every panel, by the name in its caption.
        self.panels: dict[str, BlankPanel] = {}
        for spec in PANELS:
            panel = BlankPanel(CAPTION_TEMPLATE.format(name=spec.name), self)
            layout.addWidget(panel, spec.row, spec.column, spec.row_span, spec.column_span)
            self.panels[spec.name] = panel

        for row, stretch in enumerate(ROW_STRETCH):
            layout.setRowStretch(row, stretch)
        # Columns share evenly, so a two-column span is twice a one-column span
        # rather than whatever its contents happen to ask for.
        for column in range(4):
            layout.setColumnStretch(column, 1)
