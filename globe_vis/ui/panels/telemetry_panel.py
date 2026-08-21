from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from globe_vis.app.telemetry import telemetry_rows
from globe_vis.cameras.state import CameraMode
from globe_vis.ui.panels.pill_switch import PillSwitch
from globe_vis.ui.panels.side_panel import SidePanel
from globe_vis.ui.panels.telemetry_view import TelemetryView

if TYPE_CHECKING:
    from globe_vis.app.state import AppState


class TelemetryPanel(SidePanel):
    """Right dock: which view, which feed, and what the focused aircraft is doing.

    Same contract as the traffic panel - it displays state and emits intent,
    leaving the commands to the window.
    """

    view_requested = Signal(str)
    source_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.view_switch = PillSwitch([mode.value for mode in CameraMode], self)
        # Source options are filled in from the command layer, so the widget
        # never carries its own idea of which feeds exist.
        self.source_switch = PillSwitch(parent=self)
        self.telemetry_view = TelemetryView(self)

        self.add_section("VIEW", self.view_switch)
        self.add_section("SOURCE", self.source_switch)
        self.add_section("TELEMETRY", self.telemetry_view)

        self.view_switch.selection_changed.connect(self.view_requested)
        self.source_switch.selection_changed.connect(self.source_requested)

    def set_source_options(self, names: list[str]) -> None:
        """Offer these feeds, in this order."""
        self.source_switch.set_options(names)

    def update_from(self, app_state: AppState) -> None:
        """Redraw from the application state, silently so nothing echoes back."""
        self.view_switch.set_selected(app_state.camera_mode.value)
        self.source_switch.set_selected(app_state.active_source_name)
        self.telemetry_view.set_rows(telemetry_rows(app_state.focus_track))
