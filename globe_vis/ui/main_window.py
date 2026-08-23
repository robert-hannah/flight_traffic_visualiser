from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QMainWindow,
    QStackedWidget,
    QTabBar,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from globe_vis.app.telemetry import hover_summary_rows, hover_title
from globe_vis.cameras.state import CameraMode
from globe_vis.ui.pages.data_page import DataPage
from globe_vis.ui.panels.hover_card import HoverCard
from globe_vis.ui.panels.readout_bar import EMPTY_SLOT_TEXT, ReadoutBar
from globe_vis.ui.panels.telemetry_panel import TelemetryPanel
from globe_vis.ui.panels.traffic_panel import TrafficPanel

if TYPE_CHECKING:
    from globe_vis.app.state import AppState

DEFAULT_WINDOW_SIZE_PX = (1600, 950)
DOCK_WIDTH_PX = 260

GLOBE_TAB_CAPTION = "GLOBE"
DATA_TAB_CAPTION = "DATA"

# Indent of the tab bar from the window's left edge, matching the margin the data
# page's outermost regions sit at, so the two line up.
TAB_BAR_MARGIN_PX = 10

# Qt reports one notch as 120 eighths of a degree. High-resolution devices send
# smaller values, and keeping them fractional is what makes trackpad zoom smooth.
WHEEL_EIGHTHS_PER_NOTCH = 120.0

# Fallback for devices that report pixels but no angle. 50 px per notch is the
# convention Qt's own examples use.
WHEEL_PIXELS_PER_NOTCH = 50.0


class MainWindow(QMainWindow):
    """The application shell: a tabbed centre, docks either side.

    Two pages. GLOBE is the render view with a readout bar above and below; DATA
    is a grid of regions for figures that do not belong over the map. The docks
    describe the globe, so they come and go with its tab.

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

        # Where the cursor last was, in global coordinates, so the card can be
        # repositioned on a data update as well as on a mouse move.
        self._cursor_global: QPoint | None = None

        # Before the tabs, whose change signal reads it. Nothing is in it yet on
        # the first emission, which is correct - there are no docks to hide.
        self._docks: list[QDockWidget] = []

        self._build_central_widget(scene_builder)
        self._build_docks()
        self._wire_actions()

    def _build_central_widget(self, scene_builder: Callable[[QtInteractor], Any]) -> None:
        """Tab bar across the top of the window, with the pages stacked below it.

        NOT A QTabWidget. That keeps its bar inside the central area, and the
        central area sits *between* the docks - so the bar would start right of
        the left dock on the globe page and jump to the window edge on the data
        page, where the docks are hidden. The bar goes in the menu widget slot
        instead, which spans the whole window above the dock areas, and stays put.
        """
        self.tab_bar = QTabBar(self)
        self.tab_bar.setObjectName("MainTabs")
        # The base is the hairline a QTabWidget's pane would supply; the header
        # below draws its own, full width.
        self.tab_bar.setDrawBase(False)

        header = QWidget(self)
        header.setObjectName("TabHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(TAB_BAR_MARGIN_PX, 4, 0, 0)
        header_layout.setSpacing(0)
        header_layout.addWidget(self.tab_bar)
        header_layout.addStretch(1)
        self.setMenuWidget(header)

        self.pages = QStackedWidget(self)
        self.setCentralWidget(self.pages)

        self.globe_page = self._build_globe_page(scene_builder)
        self._add_page(GLOBE_TAB_CAPTION, self.globe_page)
        self.data_page = DataPage(self)
        self._add_page(DATA_TAB_CAPTION, self.data_page)

        self.tab_bar.currentChanged.connect(self._on_tab_changed)

    def _add_page(self, caption: str, page: QWidget) -> None:
        """Add a page and the tab that selects it, keeping the two indexes aligned."""
        self.pages.addWidget(page)
        self.tab_bar.addTab(caption)

    def show_page(self, page: QWidget) -> None:
        """Bring a page to the front, as clicking its tab would."""
        self.tab_bar.setCurrentIndex(self.pages.indexOf(page))

    def _build_globe_page(self, scene_builder: Callable[[QtInteractor], Any]) -> QWidget:
        """Stack the readout bars and the render view.

        The bars are layout children rather than dock widgets: they are fixed
        furniture, and this way they span exactly the width of the render view
        instead of the whole window.
        """
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.top_bar = ReadoutBar(page)
        self.interactor = QtInteractor(page)
        self.bottom_bar = ReadoutBar(page)

        layout.addWidget(self.top_bar)
        layout.addWidget(self.interactor, 1)
        layout.addWidget(self.bottom_bar)

        # Intercepted before QVTKRenderWindowInteractor sees the event: its own
        # handler accumulates the delta and drops the remainder once it crosses a
        # notch, which is what made trackpad zoom feel stepped.
        self.interactor.installEventFilter(self)

        # Floats over the render view rather than living in the layout, so it can
        # follow the cursor. Hidden until something is hovered. Parented to the
        # window, not the page, because it is a top-level tool window either way.
        self.hover_card = HoverCard(self)

        # Built last: the controller takes over the interactor's mouse events and
        # needs the interactor to exist first.
        self.scene = scene_builder(self.interactor)
        return page

    def _on_tab_changed(self, index: int) -> None:
        """Raise the selected page, and show the docks only alongside the globe.

        The docks list aircraft and toggle map layers, so on the data page they
        would be chrome for something not on screen. The hover card has to go
        too: it is a top-level window, so nothing hides it just because the view
        it belongs to stopped being visible.
        """
        self.pages.setCurrentIndex(index)
        showing_globe = self.pages.widget(index) is self.globe_page
        for dock in self._docks:
            dock.setVisible(showing_globe)
        if not showing_globe:
            self._end_hover()

    def _build_docks(self) -> None:
        """Put a panel in each dock. Each panel owns its own contents, so this
        stays a layout decision rather than a list of every widget."""
        self.traffic_panel = TrafficPanel(self)
        self._add_dock("TRAFFIC", Qt.LeftDockWidgetArea, self.traffic_panel)

        self.telemetry_panel = TelemetryPanel(self)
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
        self._docks.append(dock)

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

        # Panels ask; the window turns each ask into a command. Every route into
        # the application converges here rather than in the widgets.
        self.telemetry_panel.set_source_options(app_state.available_source_names)
        self.telemetry_panel.source_requested.connect(app_state.set_source)
        self.telemetry_panel.view_requested.connect(self._request_camera_mode)
        self.traffic_panel.focus_requested.connect(app_state.set_focus)
        self.traffic_panel.layer_toggled.connect(self._set_layer_visible)

        for label, key, command in (
            ("Toggle graticule", "G", app_state.toggle_graticule),
            ("Toggle minor graticule", "M", app_state.toggle_minor_graticule),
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

    def _set_layer_visible(self, layer_name: str, visible: bool) -> None:
        """Route a layer checkbox to its command."""
        if self._app_state is None:
            return
        commands = {
            "GRATICULE": self._app_state.set_graticule_visible,
            "MINOR GRID": self._app_state.set_minor_graticule_visible,
            "TRAFFIC": self._app_state.set_traffic_visible,
            "TRAILS": self._app_state.set_trails_visible,
        }
        commands[layer_name](visible)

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
            self.telemetry_panel.update_from(self._app_state)

    def _on_app_state_changed(self, app_state: AppState) -> None:
        """Repaint from the state. Cheap enough to redo wholesale."""
        self.top_bar.set_left(f"MODE {app_state.camera_mode.value}")
        self.top_bar.set_centre(f"TRACKS {len(app_state.tracks)}")
        self.top_bar.set_right(f"FOCUS {app_state.focus_icao or EMPTY_SLOT_TEXT}")
        # Panels reflect the state silently, so nothing echoes back as a command.
        self.traffic_panel.update_from(app_state)
        self.telemetry_panel.update_from(app_state)
        # Also on data updates, so a hovered aircraft's figures keep ticking.
        self._refresh_hover_card()

    def eventFilter(self, watched, event) -> bool:
        """Take the wheel from the render view, and watch the cursor for hovering.

        Only the wheel is consumed. Mouse moves are passed on: the camera
        controller drags on the same events, and swallowing them here would stop
        the view moving at all.
        """
        if watched is self.interactor:
            if event.type() == QEvent.Wheel and self.wheel_zoom_handler is not None:
                self.wheel_zoom_handler(self._wheel_notches(event))
                return True
            if event.type() == QEvent.MouseMove:
                self._on_cursor_moved(event)
            elif event.type() in (QEvent.Leave, QEvent.WindowDeactivate):
                self._end_hover()
        return super().eventFilter(watched, event)

    def _on_cursor_moved(self, event) -> None:
        """Ask what is under the cursor and keep the card beside it."""
        if self._app_state is None:
            return
        # A held button is a camera gesture, not an enquiry - and a card trailing
        # the cursor through a drag is just something in the way.
        if event.buttons() != Qt.NoButton:
            self._end_hover()
            return

        self._cursor_global = event.globalPosition().toPoint()
        # Set before asking, because the answer may notify and the listener
        # repositions the card from this.
        self._app_state.hover_at_screen(*self._device_pixels(event.position()))
        self._refresh_hover_card()

    def _device_pixels(self, widget_position) -> tuple[float, float]:
        """Qt widget point to the VTK display pixels picking works in.

        Two conversions, both easy to miss: Qt measures logical points from the
        top of the widget, VTK measures device pixels from the bottom. On a 1x
        display only the flip shows up, which is how this stays hidden until
        someone runs it on a scaled screen.
        """
        ratio = self.interactor.devicePixelRatioF()
        return (
            widget_position.x() * ratio,
            (self.interactor.height() - widget_position.y()) * ratio,
        )

    def _end_hover(self) -> None:
        """Forget the cursor: it left the view, or it is dragging the camera."""
        self._cursor_global = None
        if self._app_state is not None:
            self._app_state.clear_hover()
        self.hover_card.hide()

    def _refresh_hover_card(self) -> None:
        """Show, move or hide the card to match the hovered aircraft."""
        track = self._app_state.hovered_track if self._app_state is not None else None
        if track is None or self._cursor_global is None:
            self.hover_card.hide()
            return
        self.hover_card.show_for(
            hover_title(track),
            hover_summary_rows(track),
            self._cursor_global,
            self._render_view_bounds(),
        )

    def _render_view_bounds(self) -> QRect:
        """The render view in global coordinates, so the card stays over the map
        rather than spilling across a dock."""
        return QRect(self.interactor.mapToGlobal(QPoint(0, 0)), self.interactor.size())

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
        # A tool window is not a child in the window-system sense, so it outlives
        # its parent's close and is left on screen with nothing behind it.
        self.hover_card.hide()
        self.interactor.close()
        event.accept()
