from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QLabel, QWidget

TELEMETRY_STYLE_SHEET = """
QLabel[role="field"] {
    color: rgb(126, 134, 141);
    font-family: Menlo, Consolas, monospace;
    font-size: 10px;
    letter-spacing: 1px;
}
QLabel[role="value"] {
    color: rgb(225, 232, 238);
    font-family: Menlo, Consolas, monospace;
    font-size: 11px;
}
"""

FIELD_COLUMN_WIDTH_PX = 86


class TelemetryView(QWidget):
    """A fixed set of label-and-value rows for the focused aircraft.

    Rows are built once and only their text is rewritten, so nothing moves as
    values change - a readout whose lines shuffle is one you have to re-read from
    the top. Monospace for the same reason: digits must not shift sideways when a
    9 becomes a 10.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet(TELEMETRY_STYLE_SHEET)
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(0, 2, 0, 2)
        self._layout.setHorizontalSpacing(8)
        self._layout.setVerticalSpacing(3)
        self._layout.setColumnMinimumWidth(0, FIELD_COLUMN_WIDTH_PX)
        self._value_labels: dict[str, QLabel] = {}

    def set_rows(self, rows: list[tuple[str, str]]) -> None:
        """Show these label/value pairs, building the rows the first time."""
        if not self._value_labels:
            self._build_rows([label for label, _ in rows])
        for label, value in rows:
            self._value_labels[label].setText(value)

    def _build_rows(self, field_labels: list[str]) -> None:
        for row, field_label in enumerate(field_labels):
            name = QLabel(field_label, self)
            name.setProperty("role", "field")
            name.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

            value = QLabel("", self)
            value.setProperty("role", "value")
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)

            self._layout.addWidget(name, row, 0)
            self._layout.addWidget(value, row, 1)
            self._value_labels[field_label] = value
