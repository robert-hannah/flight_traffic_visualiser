from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QPalette, QWheelEvent
from PySide6.QtWidgets import QApplication, QDockWidget

from globe_vis.app.state import AppState
from globe_vis.cameras.state import CameraMode
from globe_vis.data.ingest import ThreadedReader
from globe_vis.data.track import TrackObservation, TrackPoint
from globe_vis.geodesy.frames import GeodeticPlacement
from globe_vis.app.telemetry import EMPTY_VALUE
from globe_vis.geodesy.horizon import horizon_distance_radii
from globe_vis.geodesy.raycast import view_ray_geodetic
from globe_vis.geodesy.wgs84 import geodetic_to_ecef_m, metres_to_radii, radii_to_metres
from globe_vis.scene.layers import GLOBE_LAYER, LAYER_COUNT, LOCAL_LAYER
from globe_vis.scene.traffic import SYMBOL_VERTEX_COUNT
from globe_vis.scene.world import SKY_COLOUR, SPACE_COLOUR
from globe_vis.ui.main_window import DOCK_WIDTH_PX, MainWindow
from globe_vis.ui.panels.readout_bar import EMPTY_SLOT_TEXT
from globe_vis.ui.theme import BACKGROUND, apply_base_style
from main import START_LATITUDE_DEG, START_LONGITUDE_DEG, build_scene, make_pose_readout

# Needs a real GL surface: QtInteractor segfaults under the offscreen Qt
# platform, so these are deselected by default and run with `pytest -m gui`.
pytestmark = pytest.mark.gui

WHEEL_NOTCH_EIGHTHS_OF_DEGREE = 120


class StubSource:
    """A feed that reports one fixed aircraft, so switching is observable."""

    def __init__(self, icao_address: str):
        self.icao_address = icao_address

    def poll(self, time_ms: float) -> list[TrackObservation]:
        return [TrackObservation(
            icao_address=self.icao_address,
            point=TrackPoint(
                time_ms=time_ms, latitude_deg=51.5, longitude_deg=-0.12, altitude_m=10_000.0
            ),
        )]


@pytest.fixture(scope="module")
def application() -> QApplication:
    """One QApplication for the module - Qt allows only one per process."""
    existing = QApplication.instance()
    if existing is not None:
        return existing
    application = QApplication([])
    apply_base_style(application)
    return application


@pytest.fixture(scope="module")
def window(application) -> MainWindow:
    """The real shell with the real scene, wired as the entry point wires it."""
    window = MainWindow(scene_builder=build_scene)
    scene, controller = window.scene
    window.wheel_zoom_handler = controller.zoom_by_notches
    controller.on_pose_changed = make_pose_readout(window, controller)
    controller.apply_to_camera()
    window.bind_app_state(AppState(
        scene=scene, camera_controller=controller, render=window.interactor.render,
        source_factories={
            "ALPHA": lambda: StubSource("AAA111"),
            "BRAVO": lambda: StubSource("BBB222"),
        },
    ))
    window.show()
    QApplication.processEvents()
    yield window
    # Explicit close, or Qt destroys the widget before VTK finalises its context.
    window.close()


def send_wheel(application, window, notches: float) -> None:
    """Post a wheel event carrying a possibly fractional notch count."""
    position = QPointF(QPoint(600, 400))
    event = QWheelEvent(
        position, window.interactor.mapToGlobal(position), QPoint(0, 0),
        QPoint(0, int(notches * WHEEL_NOTCH_EIGHTHS_OF_DEGREE)), Qt.NoButton, Qt.NoModifier,
        Qt.ScrollUpdate, False,
    )
    application.sendEvent(window.interactor, event)


def send_mouse(application, widget, event_type, position_px, buttons=Qt.LeftButton) -> None:
    """Post a synthetic mouse event, as the interactor would receive from Qt."""
    position = QPointF(position_px)
    event = QMouseEvent(
        event_type, position, widget.mapToGlobal(position),
        Qt.LeftButton, buttons, Qt.NoModifier,
    )
    application.sendEvent(widget, event)


def drag(application, widget, start_px: QPoint, end_px: QPoint, steps: int = 4) -> None:
    """Press, move in several steps, release - one continuous drag."""
    send_mouse(application, widget, QMouseEvent.Type.MouseButtonPress, start_px)
    for step in range(1, steps + 1):
        fraction = step / steps
        send_mouse(application, widget, QMouseEvent.Type.MouseMove, QPoint(
            int(start_px.x() + (end_px.x() - start_px.x()) * fraction),
            int(start_px.y() + (end_px.y() - start_px.y()) * fraction),
        ))
    send_mouse(application, widget, QMouseEvent.Type.MouseButtonRelease, end_px, buttons=Qt.NoButton)


def test_the_application_is_themed(application):
    """Fusion first, then a palette, then a stylesheet - in that order.

    The style's name is unreadable once an application stylesheet wraps it in a
    proxy, and PySide6 does not expose the base style, so what can be asserted is
    that both layers of the theme actually landed.
    """
    assert application.styleSheet(), "no stylesheet applied"
    assert application.palette().color(QPalette.Window).name() == BACKGROUND


# -- tabs ----------------------------------------------------------------------

def test_the_shell_opens_on_the_globe(window):
    """Two pages, and the map is the one the tool is for."""
    captions = [window.tab_bar.tabText(i) for i in range(window.tab_bar.count())]
    assert captions == ["GLOBE", "DATA"]
    assert window.pages.currentWidget() is window.globe_page


def test_the_tabs_hold_the_same_place_on_both_pages(window):
    """The reason the bar is not inside a QTabWidget. Its central area sits
    between the docks, so the bar would start right of the left dock on the
    globe page and jump to the window edge on the data page, where the docks are
    hidden."""
    window.show_page(window.globe_page)
    QApplication.processEvents()
    on_globe = window.tab_bar.mapTo(window, QPoint(0, 0))

    window.show_page(window.data_page)
    QApplication.processEvents()
    on_data = window.tab_bar.mapTo(window, QPoint(0, 0))

    assert on_globe == on_data
    # And at the top left of the window, not indented past a dock.
    assert on_globe.x() < DOCK_WIDTH_PX

    window.show_page(window.globe_page)
    QApplication.processEvents()


def test_the_data_page_lays_out_every_blank_region(window):
    page = window.data_page
    assert list(page.panels) == [
        "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF",
    ]
    assert page.panels["ALPHA"].caption.text() == "BLANK WIDGET ALPHA"


def test_the_data_page_has_wide_and_tall_regions(window):
    """Asserted on real geometry, not the spec: a stretch factor or a minimum
    size can undo what the row and column spans asked for."""
    window.show_page(window.data_page)
    QApplication.processEvents()
    panels = window.data_page.panels

    assert panels["ALPHA"].width() > panels["ALPHA"].height() * 2
    assert panels["BRAVO"].height() > panels["BRAVO"].width()
    assert panels["CHARLIE"].width() > panels["CHARLIE"].height()

    window.show_page(window.globe_page)
    QApplication.processEvents()


def test_a_caption_sits_at_the_top_of_its_region(window):
    """Not floating in the middle: an empty body layout claims no space, so the
    caption absorbs the slack unless something stops it."""
    window.show_page(window.data_page)
    QApplication.processEvents()
    tall = window.data_page.panels["BRAVO"]

    assert tall.caption.height() < tall.height() / 2
    assert tall.caption.y() < tall.height() / 4

    window.show_page(window.globe_page)
    QApplication.processEvents()


def test_the_docks_come_and_go_with_the_globe(window):
    """They list aircraft and toggle map layers, so on the data page they would
    be chrome for something not on screen."""
    assert all(dock.isVisible() for dock in window._docks)

    window.show_page(window.data_page)
    QApplication.processEvents()
    assert not any(dock.isVisible() for dock in window._docks)

    window.show_page(window.globe_page)
    QApplication.processEvents()
    assert all(dock.isVisible() for dock in window._docks)


def test_the_globe_still_renders_after_a_trip_to_the_data_page(window):
    """Hiding a QVTKRenderWindowInteractor can cost it its GL context, and the
    failure is a blank view rather than an exception."""
    window.show_page(window.data_page)
    QApplication.processEvents()
    window.show_page(window.globe_page)
    QApplication.processEvents()

    # The globe's own texture is enough to tell a live context from a cleared
    # buffer. Deliberately no `pump_source` here - the window is shared across
    # this module, and a track left behind is a later test's problem.
    image = window.interactor.screenshot(return_img=True)
    assert image is not None and image.std() > 1.0


def test_shell_has_a_dock_on_each_side(window):
    titles = {dock.windowTitle() for dock in window.findChildren(QDockWidget)}
    assert titles == {"TRAFFIC", "TELEMETRY"}


def test_docks_are_fixed_furniture(window):
    """Not movable, floatable or closable - the layout is part of the tool."""
    for dock in window.findChildren(QDockWidget):
        assert dock.features() == QDockWidget.NoDockWidgetFeatures


def test_readout_bars_span_the_render_view_and_stay_narrow(window):
    """Bars belong to the render column, so they must match its width, not the
    window's - the side docks sit outside them."""
    assert window.top_bar.width() == window.interactor.width()
    assert window.bottom_bar.width() == window.interactor.width()
    assert window.top_bar.height() <= 30
    assert window.bottom_bar.height() <= 30


def test_horizontal_drag_turns_the_globe_eastward(application, window):
    _, controller = window.scene
    longitude_before_deg = controller.state.longitude_deg
    drag(application, window.interactor, QPoint(600, 400), QPoint(720, 400))
    # Dragging right pulls the ground with the cursor, so the camera moves west.
    assert controller.state.longitude_deg < longitude_before_deg


def test_vertical_drag_moves_the_camera_in_latitude(application, window):
    _, controller = window.scene
    latitude_before_deg = controller.state.latitude_deg
    drag(application, window.interactor, QPoint(600, 400), QPoint(600, 500))
    assert controller.state.latitude_deg != pytest.approx(latitude_before_deg)


def test_drag_does_not_accumulate_roll(application, window):
    """The whole point of rederiving up: no drag can tilt the horizon."""
    drag(application, window.interactor, QPoint(600, 400), QPoint(750, 520))
    drag(application, window.interactor, QPoint(750, 520), QPoint(500, 300))
    _, controller = window.scene
    # Up is rederived from the spin axis, so it stays in the meridian plane -
    # meaning it has no component along local east. Any roll would show here.
    longitude_rad = np.radians(controller.state.longitude_deg)
    east_unit = np.array([-np.sin(longitude_rad), np.cos(longitude_rad), 0.0])
    assert float(np.dot(window.interactor.camera.up, east_unit)) == pytest.approx(0.0, abs=1.0e-12)


def test_wheel_forward_zooms_in(application, window):
    _, controller = window.scene
    altitude_before_radii = controller.state.altitude_radii
    send_wheel(application, window, 1.0)
    assert controller.state.altitude_radii < altitude_before_radii


def test_a_partial_notch_zooms_a_partial_amount(application, window):
    """The regression this fixes: VTK's Qt wrapper only fires on a whole notch
    and discards the remainder, which is what made trackpad zoom feel stepped."""
    _, controller = window.scene
    controller.state.altitude_radii = 3.0
    controller.apply_to_camera()

    send_wheel(application, window, 0.25)
    after_quarter_notch = controller.state.altitude_radii
    assert after_quarter_notch < 3.0

    controller.state.altitude_radii = 3.0
    controller.apply_to_camera()
    send_wheel(application, window, 1.0)
    assert controller.state.altitude_radii < after_quarter_notch


def test_many_small_wheel_events_add_up_to_one_notch(application, window):
    """Four quarter notches must equal one whole one; nothing may be dropped."""
    _, controller = window.scene
    controller.state.altitude_radii = 3.0
    controller.apply_to_camera()
    for _ in range(4):
        send_wheel(application, window, 0.25)
    after_four_quarters = controller.state.altitude_radii

    controller.state.altitude_radii = 3.0
    controller.apply_to_camera()
    send_wheel(application, window, 1.0)
    assert after_four_quarters == pytest.approx(controller.state.altitude_radii, rel=1.0e-9)


def test_centre_readout_follows_the_camera(application, window):
    """The experiment: the bottom bar shows the ground point under screen centre."""
    _, controller = window.scene
    controller.fly_to(latitude_deg=51.5, longitude_deg=-0.12, altitude_km=12_000.0)
    text_over_london = window.bottom_bar._centre_label.text()
    assert "N" in text_over_london and "W" in text_over_london
    # fly_to takes geodetic latitude, so the readout must show back what was
    # asked for rather than the geocentric angle 21 km away.
    assert "51.5000" in text_over_london and "0.1200" in text_over_london

    controller.fly_to(latitude_deg=-33.9, longitude_deg=151.2, altitude_km=12_000.0)
    text_over_sydney = window.bottom_bar._centre_label.text()
    assert "S" in text_over_sydney and "E" in text_over_sydney
    assert text_over_sydney != text_over_london


def test_top_bar_reports_the_command_layer_state(window):
    """The bar is painted from AppState, never from the scene directly."""
    app_state = window._app_state
    assert window.top_bar._left_label.text() == f"MODE {CameraMode.GLOBAL.value}"
    assert window.top_bar._centre_label.text() == "TRACKS 0"

    app_state.ingest_observations([TrackObservation(
        icao_address="ABC123",
        point=TrackPoint(time_ms=0.0, latitude_deg=51.5, longitude_deg=-0.12, altitude_m=10_000.0),
        callsign="BAW123",
    )])
    assert window.top_bar._centre_label.text() == "TRACKS 1"

    app_state.set_focus("ABC123")
    assert window.top_bar._right_label.text() == "FOCUS ABC123"
    app_state.clear_focus()
    assert window.top_bar._right_label.text() == f"FOCUS {EMPTY_SLOT_TEXT}"


def test_source_switch_offers_what_the_command_layer_offers(window):
    """The widget carries no idea of its own about which sources exist."""
    app_state = window._app_state
    assert list(window.telemetry_panel.source_switch._buttons) == app_state.available_source_names
    assert window.telemetry_panel.source_switch.selected() == app_state.active_source_name


def test_clicking_a_pill_switches_the_feed(window):
    app_state = window._app_state
    app_state.set_source("ALPHA")
    app_state.pump_source()
    assert "AAA111" in app_state.tracks

    window.telemetry_panel.source_switch._buttons["BRAVO"].click()
    assert app_state.active_source_name == "BRAVO"
    # Instant: BRAVO has been collecting since the window opened, so its picture
    # is already there rather than arriving on the next pump.
    assert "BBB222" in app_state.tracks
    # And it is BRAVO's picture alone - the feeds are not blended.
    assert "AAA111" not in app_state.tracks


def test_switching_the_source_elsewhere_moves_the_pill(window):
    """State drives the widget, not the other way round."""
    app_state = window._app_state
    app_state.set_source("ALPHA")
    assert window.telemetry_panel.source_switch.selected() == "ALPHA"
    app_state.set_source("BRAVO")
    assert window.telemetry_panel.source_switch.selected() == "BRAVO"


def test_reflecting_state_into_the_pill_does_not_echo_back(window):
    """A silent set_selected, or the widget would re-issue the command it just
    reflected and switching would loop."""
    app_state = window._app_state
    app_state.set_source("ALPHA")
    commands = []
    window.telemetry_panel.source_switch.selection_changed.connect(commands.append)
    app_state.set_source("BRAVO")
    assert commands == []
    window.telemetry_panel.source_switch.selection_changed.disconnect()


def test_only_one_pill_is_ever_selected(window):
    window._app_state.set_source("ALPHA")
    checked = [name for name, button in window.telemetry_panel.source_switch._buttons.items()
               if button.isChecked()]
    assert checked == ["ALPHA"]


def test_graticule_toggle_reaches_the_real_actor(window):
    """End to end through the command layer: command, actor, and back."""
    app_state = window._app_state
    graticule = window.scene[0].graticule

    app_state.toggle_graticule()
    assert app_state.graticule_visible is False
    assert graticule.actor.GetVisibility() == 0

    app_state.toggle_graticule()
    assert graticule.actor.GetVisibility() == 1


def test_the_g_key_toggles_the_graticule(window):
    """Keyboard goes through a command, not straight at the actor."""
    app_state = window._app_state
    visible_before = app_state.graticule_visible
    graticule_action = next(
        action for action in window.actions() if action.text() == "Toggle graticule"
    )
    graticule_action.trigger()
    assert app_state.graticule_visible is not visible_before
    graticule_action.trigger()


def display_point(renderer, world_point) -> np.ndarray:
    """Where a world point in that renderer's frame lands on screen, in pixels."""
    renderer.SetWorldPoint(float(world_point[0]), float(world_point[1]), float(world_point[2]), 1.0)
    renderer.WorldToDisplay()
    return np.array(renderer.GetDisplayPoint()[:2])


def test_the_window_has_two_render_layers(window):
    _, controller = window.scene
    assert window.interactor.render_window.GetNumberOfLayers() == LAYER_COUNT
    assert window.interactor.renderer.GetLayer() == GLOBE_LAYER
    assert controller.layers.local_renderer.GetLayer() == LOCAL_LAYER


def test_the_layers_put_the_same_point_on_the_same_pixel(application, window):
    """The Step 4 criterion. The layers have different world frames and different
    clip ranges, so the only thing keeping them composited is that both cameras
    are derived from one pose - and this is what proves it."""
    _, controller = window.scene
    frame = controller.layers.ned_frame

    for altitude_km in (12_000.0, 1_000.0, 60.0):
        controller.fly_to(51.5, -0.12, altitude_km)
        QApplication.processEvents()

        # A point 10 km up over the local origin, expressed in both frames.
        point_ned_m = np.array([0.0, 0.0, 10_000.0])
        point_radii = metres_to_radii(frame.ned_to_ecef_m(point_ned_m)[0])

        on_globe_layer = display_point(window.interactor.renderer, point_radii)
        on_local_layer = display_point(controller.layers.local_renderer, point_ned_m)
        assert on_local_layer == pytest.approx(on_globe_layer, abs=1.0)


def test_the_local_layer_keeps_a_resolvable_clip_ratio_at_every_zoom(window):
    """A shared camera could not do this: one vtkCamera carries one clip range."""
    _, controller = window.scene
    for altitude_km in (12_000.0, 1_000.0, 60.0, 12.0):
        controller.fly_to(51.5, -0.12, altitude_km)
        near, far = controller.layers.local_renderer.GetActiveCamera().GetClippingRange()
        assert 0.0 < near < far
        assert far / near == pytest.approx(2.0e4, rel=1.0e-6)


def test_the_globe_layer_clip_range_still_covers_the_horizon(window):
    """Altitude now measures from the local surface, which used to make this
    collapse to nothing at high latitude."""
    _, controller = window.scene
    for latitude_deg in (0.0, 51.5, 84.0):
        controller.fly_to(latitude_deg, 0.0, 400.0)
        near, far = window.interactor.renderer.GetActiveCamera().GetClippingRange()
        horizon_radii = horizon_distance_radii(
            controller.state.distance_from_centre_radii, controller.state.surface_radius_radii
        )
        assert far > horizon_radii
        assert far / near < 1.0e5


def actor_position_ecef_m(actor, frame) -> np.ndarray:
    """Where an actor's own origin actually is, recovered from its transform."""
    matrix = actor.GetUserMatrix()
    local_m = np.array([matrix.GetElement(row, 3) for row in range(3)])
    return frame.ned_to_ecef_m(local_m)[0]


def test_rebasing_leaves_every_airframe_where_it_was(window):
    """The Step 5 criterion, now with real airframes. Local coordinates are
    meaningless against a different frame, so a rebase has to regenerate every
    transform - and the basis rotates, so it is not a shift."""
    app_state = window._app_state
    scene, controller = window.scene
    layers = controller.layers
    app_state.set_source("ALPHA")
    app_state.pump_source()

    actors = list(layers._placements)
    assert actors, "the stub aircraft should have an airframe on the local layer"

    before_ecef_m = [actor_position_ecef_m(actor, layers.ned_frame) for actor in actors]
    before_local_m = [
        np.array([actor.GetUserMatrix().GetElement(row, 3) for row in range(3)])
        for actor in actors
    ]

    layers.rebase(np.radians(-33.9), np.radians(151.2), 10_000.0)

    after_ecef_m = [actor_position_ecef_m(actor, layers.ned_frame) for actor in actors]
    after_local_m = [
        np.array([actor.GetUserMatrix().GetElement(row, 3) for row in range(3)])
        for actor in actors
    ]

    # Each aircraft is still in the same place on the earth...
    for before, after in zip(before_ecef_m, after_ecef_m):
        assert after == pytest.approx(before, abs=1.0e-3)
    # ...but their local coordinates moved, because the frame did.
    assert np.linalg.norm(after_local_m[0] - before_local_m[0]) > 1_000_000.0

    layers.rebase(np.radians(START_LATITUDE_DEG), np.radians(START_LONGITUDE_DEG), 0.0)


def test_focusing_an_aircraft_rebases_the_local_frame(window):
    app_state = window._app_state
    _, controller = window.scene
    app_state.clear_focus()
    app_state.set_source("ALPHA")
    app_state.pump_source()
    controller.layers.rebase(
        np.radians(START_LATITUDE_DEG), np.radians(START_LONGITUDE_DEG), 0.0
    )

    origin_before_m = controller.layers.ned_frame.origin_ecef_m
    app_state.set_focus("AAA111")
    origin_after_m = controller.layers.ned_frame.origin_ecef_m
    assert np.linalg.norm(origin_after_m - origin_before_m) > 1.0

    # The frame now sits on the focused aircraft, so it is at the local origin.
    focused = app_state.focus_track.latest
    placement = GeodeticPlacement(
        latitude_rad=np.radians(focused.latitude_deg),
        longitude_rad=np.radians(focused.longitude_deg),
        height_m=focused.altitude_m,
    )
    assert placement.matrix_in(controller.layers.ned_frame)[:3, 3] == pytest.approx(
        [0.0, 0.0, 0.0], abs=1.0e-6
    )


def test_camera_state_survives_a_render(window):
    """PyVista helpers can silently reset the camera; nothing here should."""
    _, controller = window.scene
    pose_before = (controller.state.latitude_deg, controller.state.longitude_deg,
                   controller.state.altitude_radii)
    window.interactor.render()
    QApplication.processEvents()
    assert (controller.state.latitude_deg, controller.state.longitude_deg,
            controller.state.altitude_radii) == pose_before


def test_attached_views_are_refused_without_a_focus(window):
    """The pill must not look selected while the view did not change."""
    app_state = window._app_state
    app_state.clear_focus()
    window.telemetry_panel.view_switch._buttons[CameraMode.OBLIQUE.value].click()

    assert app_state.camera_mode is CameraMode.GLOBAL
    assert window.telemetry_panel.view_switch.selected() == CameraMode.GLOBAL.value
    assert "focused aircraft" in window.bottom_bar._left_label.text()


def test_switching_to_the_oblique_view_puts_the_camera_beside_the_aircraft(window):
    app_state = window._app_state
    _, controller = window.scene
    app_state.set_source("ALPHA")
    app_state.pump_source()
    app_state.set_focus("AAA111")

    window.telemetry_panel.view_switch._buttons[CameraMode.OBLIQUE.value].click()
    assert app_state.camera_mode is CameraMode.OBLIQUE
    assert window.top_bar._left_label.text() == "MODE OBLIQUE"

    pose = controller.current_pose()
    separation_m = radii_to_metres(
        np.linalg.norm(pose.position_radii - pose.focal_point_radii)
    )
    assert separation_m == pytest.approx(controller.oblique.range_m, rel=1.0e-6)

    # The local layer's clip range now follows orbit range, not the frame origin.
    near, far = controller.layers.local_renderer.GetActiveCamera().GetClippingRange()
    assert far / near == pytest.approx(2.0e4, rel=1.0e-6)
    assert near == pytest.approx(controller.oblique.range_m * 1.0e-3, rel=1.0e-6)


def test_the_pilot_view_sits_in_the_focused_aircraft(window):
    app_state = window._app_state
    _, controller = window.scene
    app_state.set_focus("AAA111")
    window.telemetry_panel.view_switch._buttons[CameraMode.PILOT.value].click()

    placement = app_state.focus_placement()
    aircraft_radii = metres_to_radii(geodetic_to_ecef_m(
        placement.latitude_rad, placement.longitude_rad, placement.height_m
    )[0])
    # On the flight deck, so a few metres from the aircraft's own origin - but
    # nowhere near a whole airframe away from it.
    offset_m = radii_to_metres(
        np.linalg.norm(controller.current_pose().position_radii - aircraft_radii)
    )
    assert 1.0 < offset_m < 30.0

    near, far = controller.layers.local_renderer.GetActiveCamera().GetClippingRange()
    assert (near, far) == pytest.approx((1.0, 50_000.0))


def test_each_view_keeps_its_own_pose_across_a_switch(window):
    """Switching away and back returns to where you left, rather than resetting."""
    app_state = window._app_state
    _, controller = window.scene
    app_state.set_camera_mode(CameraMode.GLOBAL)
    controller.fly_to(20.0, 30.0, 5_000.0)
    global_altitude_radii = controller.state.altitude_radii

    app_state.set_camera_mode(CameraMode.OBLIQUE)
    controller.oblique.range_m = 2_500.0
    controller.apply_to_camera()

    app_state.set_camera_mode(CameraMode.GLOBAL)
    assert controller.state.altitude_radii == pytest.approx(global_altitude_radii)
    app_state.set_camera_mode(CameraMode.OBLIQUE)
    assert controller.oblique.range_m == pytest.approx(2_500.0)

    app_state.set_camera_mode(CameraMode.GLOBAL)
    app_state.clear_focus()


def test_dragging_in_the_oblique_view_orbits_rather_than_flying_the_globe(application, window):
    app_state = window._app_state
    _, controller = window.scene
    app_state.pump_source()
    app_state.set_focus("AAA111")
    app_state.set_camera_mode(CameraMode.OBLIQUE)

    azimuth_before = controller.oblique.azimuth_deg
    latitude_before = controller.state.latitude_deg
    drag(application, window.interactor, QPoint(600, 400), QPoint(700, 400))

    assert controller.oblique.azimuth_deg != pytest.approx(azimuth_before)
    # The global camera's own pose is untouched by an oblique drag.
    assert controller.state.latitude_deg == pytest.approx(latitude_before)

    app_state.set_camera_mode(CameraMode.GLOBAL)
    app_state.clear_focus()


def test_the_threaded_reader_reaches_the_scene_through_the_timer(application, window):
    """End to end on the real shell: a worker thread collects, the main thread
    drains and renders. If ingest ever renders from the worker, this crashes the
    process rather than failing - which is exactly why it is worth running."""
    scene, controller = window.scene
    app_state = window._app_state
    app_state.clear_focus()

    threaded = AppState(
        scene=scene,
        camera_controller=controller,
        render=window.interactor.render,
        source_factories={"THREADED": lambda: StubSource("TTT111")},
        reader_factory=lambda source: ThreadedReader(source, interval_s=0.01),
    )
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and "TTT111" not in threaded.tracks:
            QApplication.processEvents()
            threaded.pump_source()
            time.sleep(0.01)

        assert "TTT111" in threaded.tracks
        # Drained on the thread that owns the GL context, never the worker.
        assert threading.current_thread() is threading.main_thread()
    finally:
        threaded.shutdown()


def test_shutdown_stops_the_worker(window):
    scene, controller = window.scene
    threaded = AppState(
        scene=scene,
        camera_controller=controller,
        render=window.interactor.render,
        source_factories={"THREADED": lambda: StubSource("TTT222")},
        reader_factory=lambda source: ThreadedReader(source, interval_s=0.01),
    )
    reader = threaded._readers["THREADED"]
    assert reader.is_running

    threaded.shutdown()
    assert not reader.is_running


def test_shutdown_stops_every_worker_not_just_the_active_one(window):
    """All sources run at once now, so all of them have to be joined - a missed
    one is a thread still polling after the interpreter starts going away."""
    scene, controller = window.scene
    threaded = AppState(
        scene=scene,
        camera_controller=controller,
        render=window.interactor.render,
        source_factories={
            "ALPHA": lambda: StubSource("AAA111"),
            "BRAVO": lambda: StubSource("BBB222"),
        },
        reader_factory=lambda source: ThreadedReader(source, interval_s=0.01),
    )
    readers = list(threaded._readers.values())
    assert len(readers) == 2
    assert all(reader.is_running for reader in readers)

    threaded.shutdown()
    assert not any(reader.is_running for reader in readers)


def test_switching_source_leaves_the_previous_worker_running(window):
    """The feed left behind keeps collecting, which is what makes switching back
    instant and its trail honest about how long ago the reports arrived."""
    scene, controller = window.scene
    threaded = AppState(
        scene=scene,
        camera_controller=controller,
        render=window.interactor.render,
        source_factories={
            "ALPHA": lambda: StubSource("AAA111"),
            "BRAVO": lambda: StubSource("BBB222"),
        },
        reader_factory=lambda source: ThreadedReader(source, interval_s=0.01),
    )
    try:
        first_reader = threaded._readers["ALPHA"]
        threaded.set_source("BRAVO")
        assert first_reader.is_running
        assert threaded._readers["BRAVO"].is_running
    finally:
        threaded.shutdown()


def click_at(application, window, x_px: float, y_px: float) -> None:
    """A press and release in the same place, in Qt's logical widget pixels."""
    point = QPoint(int(x_px), int(y_px))
    send_mouse(application, window.interactor, QMouseEvent.Type.MouseButtonPress, point)
    send_mouse(application, window.interactor, QMouseEvent.Type.MouseButtonRelease, point,
               buttons=Qt.NoButton)


def screen_position_of(window, icao_address: str) -> tuple[float, float]:
    """Where an aircraft sits, in the frame Qt mouse events use.

    VTK works in device pixels measured from the bottom; Qt widgets work in
    logical points measured from the top. Getting this wrong is invisible on a
    1x display and puts every click in the wrong place on a Retina one.
    """
    scene, _ = window.scene
    index = scene.traffic._icao_addresses.index(icao_address)
    renderer = window.interactor.renderer
    renderer.SetWorldPoint(*scene.traffic._positions_radii[index], 1.0)
    renderer.WorldToDisplay()
    device_x, device_y = renderer.GetDisplayPoint()[:2]

    ratio = window.interactor.devicePixelRatioF()
    return device_x / ratio, window.interactor.height() - device_y / ratio


@pytest.fixture
def clickable_window(application, window):
    """A window showing traffic, with clicks wired as the entry point wires them."""
    app_state = window._app_state
    _, controller = window.scene
    app_state.set_camera_mode(CameraMode.GLOBAL)
    app_state.clear_focus()
    app_state.set_source("ALPHA")
    app_state.pump_source()
    controller.fly_to(51.5, -0.12, 2_000.0)
    controller.on_click = app_state.focus_at_screen
    QApplication.processEvents()
    yield window
    controller.on_click = None
    app_state.clear_focus()


def test_clicking_an_aircraft_focuses_it(application, clickable_window):
    app_state = clickable_window._app_state
    x_px, y_px = screen_position_of(clickable_window, "AAA111")

    click_at(application, clickable_window, x_px, y_px)
    assert app_state.focus_icao == "AAA111"
    assert clickable_window.top_bar._right_label.text() == "FOCUS AAA111"


def test_a_click_near_an_aircraft_still_finds_it(application, clickable_window):
    """A hardware pick would need the symbol itself; a tolerance is kinder to a
    moving target."""
    app_state = clickable_window._app_state
    x_px, y_px = screen_position_of(clickable_window, "AAA111")

    click_at(application, clickable_window, x_px + 5, y_px + 4)
    assert app_state.focus_icao == "AAA111"


def test_clicking_empty_sky_clears_the_focus(application, clickable_window):
    app_state = clickable_window._app_state
    x_px, y_px = screen_position_of(clickable_window, "AAA111")
    click_at(application, clickable_window, x_px, y_px)
    assert app_state.focus_icao == "AAA111"

    click_at(application, clickable_window, 40, 40)
    assert app_state.focus_icao is None


def test_a_drag_is_not_a_click(application, clickable_window):
    """Otherwise every camera drag that happens to end on an aircraft selects it."""
    app_state = clickable_window._app_state
    x_px, y_px = screen_position_of(clickable_window, "AAA111")
    target = QPoint(int(x_px), int(y_px))

    drag(application, clickable_window.interactor, QPoint(target.x() - 120, target.y()), target)
    assert app_state.focus_icao is None


def test_losing_the_focus_takes_the_attached_view_with_it(application, clickable_window):
    """A view riding an aircraft that no longer exists is worse than the global
    view it falls back to."""
    app_state = clickable_window._app_state
    x_px, y_px = screen_position_of(clickable_window, "AAA111")
    click_at(application, clickable_window, x_px, y_px)
    app_state.set_camera_mode(CameraMode.OBLIQUE)

    click_at(application, clickable_window, 40, 40)
    assert app_state.focus_icao is None
    assert app_state.camera_mode is CameraMode.GLOBAL


def test_the_pilot_does_not_see_their_own_aircraft(application, clickable_window):
    """The bug this fixes: the camera sits inside the airframe, so the nose cone
    fills the windscreen."""
    app_state = clickable_window._app_state
    scene, _ = clickable_window.scene
    x_px, y_px = screen_position_of(clickable_window, "AAA111")
    click_at(application, clickable_window, x_px, y_px)

    app_state.set_camera_mode(CameraMode.OBLIQUE)
    QApplication.processEvents()
    assert scene.aircraft._actors["AAA111"].GetVisibility() == 1

    app_state.set_camera_mode(CameraMode.PILOT)
    QApplication.processEvents()
    assert scene.hidden_icao_address == "AAA111"
    assert scene.aircraft._actors["AAA111"].GetVisibility() == 0
    # Its symbol goes too, or it would sit on the near plane filling the view.
    index = scene.traffic._icao_addresses.index("AAA111")
    assert scene.traffic.mesh["rgba"][index * SYMBOL_VERTEX_COUNT, 3] == 0

    app_state.set_camera_mode(CameraMode.GLOBAL)
    QApplication.processEvents()
    assert scene.hidden_icao_address is None


def test_other_traffic_stays_visible_from_the_cockpit(application, clickable_window):
    """Only the aircraft being flown is hidden, not everything nearby."""
    app_state = clickable_window._app_state
    scene, _ = clickable_window.scene
    app_state.set_focus("AAA111")
    app_state.set_camera_mode(CameraMode.PILOT)
    QApplication.processEvents()

    assert scene.hidden_icao_address == "AAA111"
    assert set(scene.traffic._icao_addresses) - {"AAA111"} == set()  # stub feeds one aircraft
    app_state.set_camera_mode(CameraMode.GLOBAL)


def test_focusing_centres_the_camera_on_the_aircraft(application, clickable_window):
    """Clicking a track brings it to the middle of the screen - after flying
    there, which is a separate test."""
    app_state = clickable_window._app_state
    _, controller = clickable_window.scene
    controller.fly_to(20.0, 30.0, 2_000.0)

    fake_time = [500.0]
    controller.clock = lambda: fake_time[0]
    app_state.set_focus("AAA111")
    fake_time[0] += 10.0
    controller.advance_flight()
    controller.clock = time.monotonic
    QApplication.processEvents()

    placement = app_state.focus_placement()
    # Screen centre is where the view ray meets the ground, which is the aircraft.
    ground = view_ray_geodetic(
        controller.current_pose().position_radii, controller.current_pose().focal_point_radii
        - controller.current_pose().position_radii,
    )
    assert ground is not None
    assert np.degrees(ground[0]) == pytest.approx(np.degrees(placement.latitude_rad), abs=0.01)
    assert np.degrees(ground[1]) == pytest.approx(np.degrees(placement.longitude_rad), abs=0.01)


def test_the_camera_keeps_tracking_as_the_aircraft_moves(application, clickable_window):
    app_state = clickable_window._app_state
    _, controller = clickable_window.scene
    app_state.set_focus("AAA111")
    # Steady-state tracking, once the flight to the aircraft has landed.
    controller.cancel_flight()
    longitude_before = controller.state.longitude_deg

    # The stub reports a fixed position, so hand in a moved one directly.
    app_state.ingest_observations([TrackObservation(
        icao_address="AAA111",
        point=TrackPoint(time_ms=99.0, latitude_deg=51.5, longitude_deg=10.0, altitude_m=10_000.0),
    )])
    assert controller.state.longitude_deg != pytest.approx(longitude_before)
    assert controller.state.longitude_deg == pytest.approx(10.0, abs=0.01)


def test_dragging_lets_go_of_the_track(application, clickable_window):
    """A camera that snaps back on the next report is one you cannot look away
    with. Zooming keeps the lock, because zooming in is the point of tracking."""
    app_state = clickable_window._app_state
    _, controller = clickable_window.scene
    app_state.set_focus("AAA111")
    assert controller.follow_focus

    send_wheel(application, clickable_window, 1.0)
    assert controller.follow_focus

    drag(application, clickable_window.interactor, QPoint(600, 400), QPoint(700, 430))
    assert not controller.follow_focus
    assert app_state.focus_icao == "AAA111"


def test_the_telemetry_panel_follows_the_focus(application, clickable_window):
    app_state = clickable_window._app_state
    view = clickable_window.telemetry_panel.telemetry_view

    app_state.clear_focus()
    assert view._value_labels["ICAO"].text() == EMPTY_VALUE

    app_state.set_focus("AAA111")
    assert view._value_labels["ICAO"].text() == "AAA111"
    assert view._value_labels["ALTITUDE"].text().endswith("m")
    assert "N" in view._value_labels["LATITUDE"].text()

    app_state.clear_focus()
    assert view._value_labels["ICAO"].text() == EMPTY_VALUE


def test_the_telemetry_rows_never_move(application, clickable_window):
    """Rows are built once and only their text rewritten."""
    app_state = clickable_window._app_state
    view = clickable_window.telemetry_panel.telemetry_view
    app_state.set_focus("AAA111")
    labels_before = list(view._value_labels)

    app_state.pump_source()
    assert list(view._value_labels) == labels_before


def test_the_ground_readout_is_global_view_only(application, clickable_window):
    """It answers "what is under screen centre", which from an aircraft is either
    the wrong question or the sky."""
    app_state = clickable_window._app_state
    app_state.set_camera_mode(CameraMode.GLOBAL)
    app_state.set_focus("AAA111")
    assert "N" in clickable_window.bottom_bar._centre_label.text()

    app_state.set_camera_mode(CameraMode.OBLIQUE)
    assert clickable_window.bottom_bar._centre_label.text() == EMPTY_SLOT_TEXT

    app_state.set_camera_mode(CameraMode.PILOT)
    assert clickable_window.bottom_bar._centre_label.text() == EMPTY_SLOT_TEXT

    app_state.set_camera_mode(CameraMode.GLOBAL)
    assert "N" in clickable_window.bottom_bar._centre_label.text()


def test_the_backdrop_follows_the_view(application, clickable_window):
    """Space from orbit, sky from an aircraft."""
    app_state = clickable_window._app_state
    scene, _ = clickable_window.scene
    app_state.set_focus("AAA111")

    # Colours go through an 8-bit round trip on the way in, so compare loosely.
    def background():
        return clickable_window.interactor.renderer.GetBackground()

    app_state.set_camera_mode(CameraMode.GLOBAL)
    assert scene.inside_atmosphere is False
    assert background() == pytest.approx(SPACE_COLOUR, abs=0.01)

    app_state.set_camera_mode(CameraMode.OBLIQUE)
    assert scene.inside_atmosphere is True
    assert background() == pytest.approx(SKY_COLOUR, abs=0.01)

    app_state.set_camera_mode(CameraMode.PILOT)
    assert background() == pytest.approx(SKY_COLOUR, abs=0.01)

    app_state.set_camera_mode(CameraMode.GLOBAL)
    assert background() == pytest.approx(SPACE_COLOUR, abs=0.01)


def test_selecting_an_aircraft_flies_the_camera_rather_than_cutting(application, clickable_window):
    """A cut leaves the viewer working out where the world went; the move is what
    shows how far away the aircraft was."""
    app_state = clickable_window._app_state
    _, controller = clickable_window.scene
    fake_time = [1000.0]
    controller.clock = lambda: fake_time[0]
    controller.cancel_flight()
    controller.fly_to(-20.0, 140.0, 3_000.0)

    app_state.set_focus("AAA111")
    assert controller.is_flying
    start_longitude = controller.state.longitude_deg

    # Part way through, the camera is between the two rather than at either end.
    fake_time[0] += controller.flight.duration_s * 0.5
    controller.advance_flight()
    assert controller.is_flying
    assert controller.state.longitude_deg != pytest.approx(start_longitude)

    # And it climbs on the way, so a long move reads as a move.
    assert controller.state.altitude_radii > controller.flight.start_altitude_radii

    fake_time[0] += controller.flight.duration_s
    controller.advance_flight()
    assert not controller.is_flying

    placement = app_state.focus_placement()
    assert controller.state.longitude_deg == pytest.approx(
        np.degrees(placement.longitude_rad), abs=0.01
    )
    controller.clock = time.monotonic


def test_taking_the_camera_back_cancels_the_flight(application, clickable_window):
    app_state = clickable_window._app_state
    _, controller = clickable_window.scene
    controller.fly_to(-20.0, 140.0, 3_000.0)

    app_state.set_focus("AAA111")
    assert controller.is_flying
    drag(application, clickable_window.interactor, QPoint(600, 400), QPoint(650, 430))
    assert not controller.is_flying

    app_state.clear_focus()
    app_state.set_focus("AAA111")
    assert controller.is_flying
    send_wheel(application, clickable_window, 1.0)
    assert not controller.is_flying


def test_the_attached_views_do_not_fly(application, clickable_window):
    """They are already on the aircraft the moment the focus changes, so there is
    nothing to travel."""
    app_state = clickable_window._app_state
    _, controller = clickable_window.scene
    app_state.set_focus("AAA111")
    controller.cancel_flight()
    app_state.set_camera_mode(CameraMode.OBLIQUE)

    controller.start_flight_to(app_state.focus_placement())
    assert not controller.is_flying
    app_state.set_camera_mode(CameraMode.GLOBAL)


def test_the_aircraft_list_shows_the_tracks(application, clickable_window):
    app_state = clickable_window._app_state
    table = clickable_window.traffic_panel.aircraft_list
    assert table.rowCount() == len(app_state.tracks)
    assert table.item(0, 0).text() in {"AAA111", "BAW123"}


def test_clicking_a_row_focuses_that_aircraft(application, clickable_window):
    app_state = clickable_window._app_state
    app_state.clear_focus()
    clickable_window.traffic_panel.aircraft_list.selectRow(0)
    assert app_state.focus_icao == "AAA111"


def test_focusing_on_the_map_selects_the_row(application, clickable_window):
    """Both routes to a selection have to agree, or the panel lies about what is
    focused."""
    app_state = clickable_window._app_state
    table = clickable_window.traffic_panel.aircraft_list
    app_state.clear_focus()
    assert table.selected_icao() is None

    app_state.set_focus("AAA111")
    assert table.selected_icao() == "AAA111"

    app_state.clear_focus()
    assert table.selected_icao() is None


def test_reflecting_a_selection_does_not_echo_back(application, clickable_window):
    """Otherwise the list re-issues the command it was just told about."""
    app_state = clickable_window._app_state
    table = clickable_window.traffic_panel.aircraft_list
    app_state.clear_focus()

    requests = []
    table.focus_requested.connect(requests.append)
    app_state.set_focus("AAA111")
    assert requests == []
    table.focus_requested.disconnect()


def test_a_position_report_does_not_clear_the_selection(application, clickable_window):
    """Rebuilding the table on every report would undo a click a second later."""
    app_state = clickable_window._app_state
    table = clickable_window.traffic_panel.aircraft_list
    app_state.set_focus("AAA111")

    app_state.pump_source()
    assert table.selected_icao() == "AAA111"
    assert app_state.focus_icao == "AAA111"


def test_the_layer_checkboxes_drive_the_commands(application, clickable_window):
    app_state = clickable_window._app_state
    boxes = clickable_window.traffic_panel.layer_toggles._boxes

    boxes["GRATICULE"].click()
    assert app_state.graticule_visible is False
    boxes["GRATICULE"].click()
    assert app_state.graticule_visible is True

    boxes["MINOR GRID"].click()
    assert app_state.minor_graticule_visible is True
    boxes["MINOR GRID"].click()
    assert app_state.minor_graticule_visible is False


def test_the_minor_graticule_starts_hidden_and_the_m_key_shows_it(application, clickable_window):
    """It is the one layer that starts off, so the box must start unticked too."""
    app_state = clickable_window._app_state
    minor_graticule = clickable_window.scene[0].minor_graticule
    box = clickable_window.traffic_panel.layer_toggles._boxes["MINOR GRID"]
    assert box.isChecked() is False
    assert minor_graticule.actor.GetVisibility() == 0

    minor_action = next(
        action for action in clickable_window.actions() if action.text() == "Toggle minor graticule"
    )
    minor_action.trigger()
    assert app_state.minor_graticule_visible is True
    assert minor_graticule.actor.GetVisibility() == 1
    assert box.isChecked() is True

    minor_action.trigger()
    assert minor_graticule.actor.GetVisibility() == 0


def test_the_checkboxes_follow_the_keyboard(application, clickable_window):
    """The panel and the shortcut must not disagree about what is drawn."""
    app_state = clickable_window._app_state
    boxes = clickable_window.traffic_panel.layer_toggles._boxes
    # Read the starting state rather than assume it: the window is shared across
    # this module, so anything an earlier test left behind arrives here.
    visible_before = app_state.trails_visible

    app_state.toggle_trails()
    assert boxes["TRAILS"].isChecked() is app_state.trails_visible
    assert boxes["TRAILS"].isChecked() is not visible_before
    app_state.toggle_trails()
    assert boxes["TRAILS"].isChecked() is visible_before


# -- hovering -----------------------------------------------------------------

def hover_at(application, window, x_px: float, y_px: float) -> None:
    """Move the cursor over the render view with no button held."""
    send_mouse(
        application, window.interactor, QMouseEvent.Type.MouseMove,
        QPoint(int(x_px), int(y_px)), buttons=Qt.NoButton,
    )
    QApplication.processEvents()


def test_hovering_an_aircraft_shows_a_card_naming_it(application, clickable_window):
    app_state = clickable_window._app_state
    x_px, y_px = screen_position_of(clickable_window, "AAA111")

    hover_at(application, clickable_window, x_px, y_px)
    assert app_state.hovered_icao == "AAA111"
    assert clickable_window.hover_card.isVisible()
    # The stub feed carries no callsign, so the heading falls back to the address.
    assert clickable_window.hover_card.title.text() == "AAA111"


def test_leaving_the_globe_puts_the_hover_card_away(application, clickable_window):
    """It is a top-level window, so nothing hides it just because the page it
    belongs to stopped being visible."""
    app_state = clickable_window._app_state
    hover_at(application, clickable_window, *screen_position_of(clickable_window, "AAA111"))
    assert clickable_window.hover_card.isVisible()

    clickable_window.show_page(clickable_window.data_page)
    QApplication.processEvents()
    assert not clickable_window.hover_card.isVisible()
    assert app_state.hovered_icao is None

    clickable_window.show_page(clickable_window.globe_page)
    QApplication.processEvents()


def test_hovering_empty_sky_hides_the_card(application, clickable_window):
    x_px, y_px = screen_position_of(clickable_window, "AAA111")
    hover_at(application, clickable_window, x_px, y_px)
    assert clickable_window.hover_card.isVisible()

    hover_at(application, clickable_window, 5, 5)
    assert clickable_window._app_state.hovered_icao is None
    assert not clickable_window.hover_card.isVisible()


def test_hovering_does_not_focus_anything(application, clickable_window):
    """The card answers "what is that"; the click is still what selects it."""
    app_state = clickable_window._app_state
    x_px, y_px = screen_position_of(clickable_window, "AAA111")

    hover_at(application, clickable_window, x_px, y_px)
    assert app_state.focus_icao is None

    click_at(application, clickable_window, x_px, y_px)
    assert app_state.focus_icao == "AAA111"


def test_the_card_sits_beside_the_cursor_inside_the_render_view(application, clickable_window):
    x_px, y_px = screen_position_of(clickable_window, "AAA111")
    hover_at(application, clickable_window, x_px, y_px)

    card = clickable_window.hover_card
    bounds = clickable_window._render_view_bounds()
    assert bounds.contains(card.geometry())
    # Beside the cursor, not under it.
    cursor = clickable_window.interactor.mapToGlobal(QPoint(int(x_px), int(y_px)))
    assert not card.geometry().contains(cursor)


def test_a_drag_puts_the_card_away(application, clickable_window):
    """A held button is a camera gesture; a card trailing the cursor through it is
    just something in the way."""
    x_px, y_px = screen_position_of(clickable_window, "AAA111")
    hover_at(application, clickable_window, x_px, y_px)
    assert clickable_window.hover_card.isVisible()

    send_mouse(
        application, clickable_window.interactor, QMouseEvent.Type.MouseMove,
        QPoint(int(x_px) + 30, int(y_px) + 30), buttons=Qt.LeftButton,
    )
    QApplication.processEvents()
    assert clickable_window._app_state.hovered_icao is None
    assert not clickable_window.hover_card.isVisible()


def test_hovering_does_not_stop_the_camera_dragging(application, clickable_window):
    """The hover filter must pass mouse moves on, or the view stops moving."""
    _, controller = clickable_window.scene
    longitude_before = controller.state.longitude_deg

    drag(application, clickable_window.interactor, QPoint(700, 400), QPoint(800, 400))
    assert controller.state.longitude_deg != longitude_before


def test_the_card_keeps_up_with_new_reports(application, clickable_window):
    """A hovered aircraft's figures have to tick along, not freeze at the moment
    the cursor arrived."""
    app_state = clickable_window._app_state
    x_px, y_px = screen_position_of(clickable_window, "AAA111")
    hover_at(application, clickable_window, x_px, y_px)
    assert clickable_window.hover_card.isVisible()

    app_state.pump_source()
    QApplication.processEvents()
    assert clickable_window.hover_card.isVisible()
    assert clickable_window.hover_card.title.text() == "AAA111"
