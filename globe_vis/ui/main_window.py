from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QLabel,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from globe_vis.cameras.state import CameraMode
from globe_vis.ui.panels.pill_switch import PillSwitch
from globe_vis.ui.panels.readout_bar import EMPTY_SLOT_TEXT, ReadoutBar
from globe_vis.ui.panels.side_panel import SidePanel
from globe_vis.ui.panels.telemetry_view import TelemetryView

from globe_vis.app.telemetry import telemetry_rows

if TYPE_CHECKING:
    from globe_vis.app.state import AppState

DEFAULT_WINDOW_SIZE_PX = (1600, 950)
DOCK_WIDTH_PX = 260

# Qt reports one notch as 120 eighths of a degree. High-resolution devices send
# smaller values, and keeping them fractional is what makes trackpad zoom smooth.
WHEEL_EIGHTHS_PER_NOTCH = 120.0

# Fallback for devices that report pixels but no angle. 50 px per notch is the
# convention Qt's own examples use.
WHEEL_PIXELS_PER_NOTCH = 50.0


class MainWindow(QMainWindow):
    """The application shell: render view centre, docks either side, readout
    bars above and below.

    Owns no VTK state. `scene_builder` is handed the interactor once it exists
    and returns whatever must stay alive - actors, the camera controller - which
    this window holds and otherwise ignores. Composition happens in the entry
    point, so the UI layer never reaches into the scene.
    """

    def __init__(self, scene_builder: Callable[[QtInteractor], Any]):
        super().__init__()
        self.setWindowTitle("Globe Visualiser")
        self.resize(*DEFAULT_WINDOW_SIZE_PX)

        # Set by the entry point. None means wheel events fall through to VTK,
        # which only understands whole notches.
        self.wheel_zoom_handler: Callable[[float], None] | None = None

        # The command layer, bound after construction because it needs the
        # camera controller, which needs the interactor this window creates.
        self._app_state: AppState | None = None

        self._build_central_widget(scene_builder)
        self._build_docks()
        self._wire_actions()

    def _build_central_widget(self, scene_builder: Callable[[QtInteractor], Any]) -> None:
        """Stack the readout bars and the render view.

        The bars are layout children rather than dock widgets: they are fixed
        furniture, and this way they span exactly the width of the render view
        instead of the whole window.
        """
        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.top_bar = ReadoutBar(central)
        self.interactor = QtInteractor(central)
        self.bottom_bar = ReadoutBar(central)

        layout.addWidget(self.top_bar)
        layout.addWidget(self.interactor, 1)
        layout.addWidget(self.bottom_bar)
        self.setCentralWidget(central)

        # Intercepted before QVTKRenderWindowInteractor sees the event: its own
        # handler accumulates the delta and drops the remainder once it crosses a
        # notch, which is what made trackpad zoom feel stepped.
        self.interactor.installEventFilter(self)

        # Built last: the controller takes over the interactor's mouse events and
        # needs the interactor to exist first.
        self.scene = scene_builder(self.interactor)

    def _build_docks(self) -> None:
        """Build the two side panels and their contents."""
        self.traffic_panel = SidePanel(self)
        self.traffic_panel.add_placeholder("Aircraft list lands with the panels step.")
        self._add_dock("TRAFFIC", Qt.LeftDockWidgetArea, self.traffic_panel)

        # Options are filled in from the command layer once it is bound, so the
        # widget never carries its own idea of which sources exist.
        self.source_switch = PillSwitch(parent=self)
        self.view_switch = PillSwitch(parent=self)
        self.telemetry_panel = SidePanel(self)
        self.telemetry_panel.add_section("VIEW", self.view_switch)
        self.telemetry_panel.add_section("SOURCE", self.source_switch)
        self.telemetry_view = TelemetryView(self)
        self.telemetry_panel.add_section("TELEMETRY", self.telemetry_view)
        self._add_dock("TELEMETRY", Qt.RightDockWidgetArea, self.telemetry_panel)

    def _add_dock(self, title: str, area: Qt.DockWidgetArea, content: QWidget) -> None:
        """Add a fixed dock. Not movable, floatable or closable - the layout is
        part of the tool, not a preference."""
        dock = QDockWidget(title, self)
        dock.setObjectName(f"dock_{title.lower()}")
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        dock.setWidget(content)
        dock.setMinimumWidth(DOCK_WIDTH_PX)
        self.addDockWidget(area, dock)

    def _wire_actions(self) -> None:
        """Keyboard at window level, so keys work whichever pane has focus.

        This is also why the VTK-side key bindings were dropped rather than
        rebuilt: Qt owns the event loop now, and one QAction covers every pane.
        """
        quit_action = QAction("Quit", self)
        quit_action.setShortcuts([QKeySequence("Q"), QKeySequence(Qt.Key_Escape)])
        quit_action.setShortcutContext(Qt.ApplicationShortcut)
        quit_action.triggered.connect(self.close)
        self.addAction(quit_action)

    def bind_app_state(self, app_state: AppState) -> None:
        """Attach the command layer and start following it.

        Everything the UI does to the scene goes through these commands - no
        panel callback touches an actor or the camera. Bound rather than passed
        to __init__ because the state needs the camera controller, which needs
        the interactor this window builds.
        """
        self._app_state = app_state
        app_state.add_listener(self._on_app_state_changed)

        self.source_switch.set_options(app_state.available_source_names)
        self.source_switch.selection_changed.connect(app_state.set_source)

        self.view_switch.set_options([mode.value for mode in CameraMode])
        self.view_switch.selection_changed.connect(self._request_camera_mode)

        for label, key, command in (
            ("Toggle graticule", "G", app_state.toggle_graticule),
            ("Toggle traffic", "T", app_state.toggle_traffic),
            ("Toggle trails", "R", app_state.toggle_trails),
            ("Global view", "1", lambda: self._request_camera_mode(CameraMode.GLOBAL.value)),
            ("Oblique view", "2", lambda: self._request_camera_mode(CameraMode.OBLIQUE.value)),
            ("Pilot view", "3", lambda: self._request_camera_mode(CameraMode.PILOT.value)),
        ):
            action = QAction(label, self)
            action.setShortcut(QKeySequence(key))
            action.setShortcutContext(Qt.ApplicationShortcut)
            action.triggered.connect(command)
            self.addAction(action)

        self._on_app_state_changed(app_state)

    def _request_camera_mode(self, mode_name: str) -> None:
        """Ask for a view, and say so in the status line if it is unavailable.

        The oblique and pilot views need a focused aircraft; refusing in the bar
        beats a traceback, and beats a pill that looks selected but changed
        nothing.
        """
        if self._app_state is None:
            return
        try:
            self._app_state.set_camera_mode(CameraMode(mode_name))
        except ValueError:
            self.bottom_bar.set_left(f"{mode_name} needs a focused aircraft")
            self.view_switch.set_selected(self._app_state.camera_mode.value)

    def _on_app_state_changed(self, app_state: AppState) -> None:
        """Repaint from the state. Cheap enough to redo wholesale."""
        self.top_bar.set_left(f"MODE {app_state.camera_mode.value}")
        self.top_bar.set_centre(f"TRACKS {len(app_state.tracks)}")
        self.top_bar.set_right(f"FOCUS {app_state.focus_icao or EMPTY_SLOT_TEXT}")
        # Silent, so reflecting the state cannot echo back as a fresh command.
        self.source_switch.set_selected(app_state.active_source_name)
        self.view_switch.set_selected(app_state.camera_mode.value)
        self.telemetry_view.set_rows(telemetry_rows(app_state.focus_track))

    def eventFilter(self, watched, event) -> bool:
        """Take the wheel from the render view so fractional deltas survive."""
        if (watched is self.interactor and event.type() == QEvent.Wheel
                and self.wheel_zoom_handler is not None):
            self.wheel_zoom_handler(self._wheel_notches(event))
            return True
        return super().eventFilter(watched, event)

    @staticmethod
    def _wheel_notches(event) -> float:
        """Convert a wheel event to a fractional notch count, positive for zoom in."""
        angle_eighths = event.angleDelta().y()
        if angle_eighths:
            return angle_eighths / WHEEL_EIGHTHS_PER_NOTCH
        # Some high-resolution devices report pixels only.
        return event.pixelDelta().y() / WHEEL_PIXELS_PER_NOTCH

    def closeEvent(self, event) -> None:
        """Shut the interactor down explicitly.

        Qt destroys the widget before VTK finalises its GL context otherwise,
        which segfaults on exit rather than raising anything catchable.
        """
        self.interactor.close()
        event.accept()
