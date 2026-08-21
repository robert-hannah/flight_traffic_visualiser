from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem, QWidget

from globe_vis.app.roster import ROSTER_COLUMNS

if TYPE_CHECKING:
    from globe_vis.app.roster import RosterRow

LIST_HEIGHT_PX = 320


class AircraftList(QTableWidget):
    """Every known aircraft, one per row, selectable.

    Emits `focus_requested` only for user clicks. Reflecting the application's
    selection back into the widget is silent, so the list cannot echo a selection
    it was just told about and loop.
    """

    focus_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(0, len(ROSTER_COLUMNS), parent)
        self.setHorizontalHeaderLabels(list(ROSTER_COLUMNS))
        self.verticalHeader().setVisible(False)
        self.setShowGrid(False)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setMinimumHeight(LIST_HEIGHT_PX)

        header = self.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for column in range(1, len(ROSTER_COLUMNS)):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)

        # The addresses currently on screen, in row order. Compared against each
        # update so a refresh can rewrite text rather than rebuild rows.
        self._icao_addresses: list[str] = []
        self._reflecting = False
        self.itemSelectionChanged.connect(self._on_selection_changed)

    def set_rows(self, rows: list[RosterRow]) -> None:
        """Show these aircraft, keeping the current selection where possible.

        Rebuilding the table wholesale would clear the selection every time a
        report arrives - a second after clicking a row, the click would come
        undone. So rows are only rebuilt when the set of aircraft changes; a
        position update just rewrites the cells.
        """
        addresses = [row.icao_address for row in rows]
        if addresses != self._icao_addresses:
            self._rebuild(rows)
            self._icao_addresses = addresses
            return

        for index, row in enumerate(rows):
            for column, value in enumerate(row.cells):
                self.item(index, column).setText(value)

    def _rebuild(self, rows: list[RosterRow]) -> None:
        """Replace every row, putting the selection back afterwards."""
        selected = self.selected_icao()
        self._reflecting = True
        try:
            self.setRowCount(len(rows))
            for index, row in enumerate(rows):
                for column, value in enumerate(row.cells):
                    item = QTableWidgetItem(value)
                    item.setTextAlignment(
                        Qt.AlignLeft | Qt.AlignVCenter if column == 0
                        else Qt.AlignRight | Qt.AlignVCenter
                    )
                    self.setItem(index, column, item)
            self._icao_addresses = [row.icao_address for row in rows]
            self._select_row(selected)
        finally:
            self._reflecting = False

    def set_selected(self, icao_address: str | None) -> None:
        """Reflect the application's selection without emitting anything."""
        if icao_address == self.selected_icao():
            return
        self._reflecting = True
        try:
            self._select_row(icao_address)
        finally:
            self._reflecting = False

    def _select_row(self, icao_address: str | None) -> None:
        if icao_address is None or icao_address not in self._icao_addresses:
            self.clearSelection()
            return
        self.selectRow(self._icao_addresses.index(icao_address))

    def selected_icao(self) -> str | None:
        """The address of the selected row, or None."""
        rows = {index.row() for index in self.selectedIndexes()}
        if len(rows) != 1:
            return None
        row = rows.pop()
        return self._icao_addresses[row] if row < len(self._icao_addresses) else None

    def _on_selection_changed(self) -> None:
        if self._reflecting:
            return
        icao_address = self.selected_icao()
        if icao_address is not None:
            self.focus_requested.emit(icao_address)
