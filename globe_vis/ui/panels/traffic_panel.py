from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from globe_vis.app.roster import roster_rows
from globe_vis.ui.panels.aircraft_list import AircraftList
from globe_vis.ui.panels.layer_toggles import LayerToggles
from globe_vis.ui.panels.side_panel import SidePanel

if TYPE_CHECKING:
    from globe_vis.app.state import AppState


class TrafficPanel(SidePanel):
    """Left dock: which aircraft exist, and which layers are drawn.

    Owns its own sections so the window does not accumulate a field per widget.
    It reads application state to display it and emits signals to ask for
    changes - it never calls a command itself, which keeps every command in one
    place in the window's wiring.
    """

    focus_requested = Signal(str)
    layer_toggled = Signal(str, bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.aircraft_list = AircraftList(self)
        self.layer_toggles = LayerToggles(self)
        self.add_section("AIRCRAFT", self.aircraft_list)
        self.add_section("LAYERS", self.layer_toggles)

        self.aircraft_list.focus_requested.connect(self.focus_requested)
        self.layer_toggles.layer_toggled.connect(self.layer_toggled)

    def update_from(self, app_state: AppState) -> None:
        """Redraw from the application state."""
        self.aircraft_list.set_rows(roster_rows(app_state.tracks))
        self.aircraft_list.set_selected(app_state.focus_icao)
        self.layer_toggles.set_states({
            "GRATICULE": app_state.graticule_visible,
            "MINOR GRID": app_state.minor_graticule_visible,
            "TRAFFIC": app_state.traffic_visible,
            "TRAILS": app_state.trails_visible,
        })
