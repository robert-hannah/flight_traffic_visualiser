from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from globe_vis.app.state import AppState, CameraMode
from globe_vis.data.track import TrackObservation, TrackPoint, TrackStore


@dataclass
class FakeLayer:
    """Records visibility changes instead of touching an actor."""

    visible: bool = True

    def set_visible(self, visible: bool) -> None:
        self.visible = visible


@dataclass
class FakeScene:
    """Records the track set it was last given, instead of building meshes."""

    graticule: FakeLayer = field(default_factory=FakeLayer)
    minor_graticule: FakeLayer = field(default_factory=lambda: FakeLayer(visible=False))
    traffic: FakeLayer = field(default_factory=FakeLayer)
    trails: FakeLayer = field(default_factory=FakeLayer)
    last_icao_addresses: list[str] = field(default_factory=list)
    last_focus_icao: str | None = None
    hidden_icao_address: str | None = None
    inside_atmosphere: bool = False
    #: What the next pick returns, so hovering and clicking can be driven without
    #: a renderer to project through.
    picked_icao: str | None = None

    def pick_aircraft(self, x_px: float, y_px: float) -> str | None:
        return self.picked_icao

    def set_tracks(self, tracks, focus_icao: str | None = None) -> None:
        self.last_icao_addresses = [track.icao_address for track in tracks]
        self.last_focus_icao = focus_icao

    def set_traffic_visible(self, visible: bool) -> None:
        self.traffic.set_visible(visible)

    def set_hidden_aircraft(self, icao_address: str | None) -> None:
        self.hidden_icao_address = icao_address

    def set_inside_atmosphere(self, inside: bool) -> None:
        self.inside_atmosphere = inside


@dataclass
class FakeCameraController:
    """Records calls. The real one needs a GL context; this does not."""

    flights: list[tuple[float, float, float]] = field(default_factory=list)
    camera_applications: int = 0
    mode: CameraMode = CameraMode.GLOBAL
    focus_placement: object | None = None
    flights_started: list = field(default_factory=list)

    def fly_to(self, latitude_deg: float, longitude_deg: float, altitude_km: float) -> None:
        self.flights.append((latitude_deg, longitude_deg, altitude_km))

    def apply_to_camera(self) -> None:
        self.camera_applications += 1

    def set_mode(self, mode: CameraMode) -> None:
        self.mode = mode

    def set_focus_placement(self, placement) -> None:
        self.focus_placement = placement

    def start_flight_to(self, placement) -> None:
        self.flights_started.append(placement)


@pytest.fixture
def app_state() -> AppState:
    """A state wired to fakes, which is the whole point of the command layer."""
    return AppState(
        scene=FakeScene(),
        camera_controller=FakeCameraController(),
        track_store=TrackStore(),
        render=lambda: None,
    )


def observation(icao_address: str, time_s: float = 0.0) -> TrackObservation:
    return TrackObservation(
        icao_address=icao_address,
        point=TrackPoint(time_s=time_s, latitude_deg=51.5, longitude_deg=-0.12, altitude_m=10_000.0),
        callsign="BAW123",
        aircraft_type_icao="A320",
    )


def test_starts_in_the_global_view_with_nothing_focused(app_state):
    assert app_state.camera_mode is CameraMode.GLOBAL
    assert app_state.focus_icao is None
    assert app_state.focus_track is None
    assert app_state.graticule_visible


def test_listeners_hear_about_a_change(app_state):
    seen = []
    app_state.add_listener(seen.append)
    app_state.ingest_observations([observation("ABC123")])
    app_state.set_focus("ABC123")
    assert len(seen) == 2
    # Listeners get the state itself, so they read whatever they need from it.
    assert seen[-1].focus_icao == "ABC123"


def test_setting_a_value_it_already_has_notifies_nobody(app_state):
    """Otherwise every repaint triggers another repaint."""
    app_state.ingest_observations([observation("ABC123")])
    app_state.set_focus("ABC123")
    seen = []
    app_state.add_listener(seen.append)
    app_state.set_focus("ABC123")
    app_state.set_graticule_visible(True)
    app_state.set_camera_mode(CameraMode.GLOBAL)
    assert seen == []


def test_focusing_an_unknown_aircraft_raises(app_state):
    """Better than silently focusing nothing when a panel's list went stale."""
    with pytest.raises(KeyError):
        app_state.set_focus("NOPE99")
    assert app_state.focus_icao is None


def test_focus_track_returns_the_track(app_state):
    app_state.ingest_observations([observation("ABC123")])
    app_state.set_focus("ABC123")
    assert app_state.focus_track.callsign == "BAW123"


def test_focus_can_be_cleared(app_state):
    app_state.ingest_observations([observation("ABC123")])
    app_state.set_focus("ABC123")
    app_state.clear_focus()
    assert app_state.focus_icao is None
    assert app_state.focus_track is None


def test_graticule_toggle_reaches_the_scene_and_renders(app_state):
    renders = []
    app_state._render = lambda: renders.append(1)

    app_state.toggle_graticule()
    assert app_state.graticule_visible is False
    assert app_state._scene.graticule.visible is False
    assert len(renders) == 1

    app_state.toggle_graticule()
    assert app_state.graticule_visible is True
    assert app_state._scene.graticule.visible is True


def test_the_minor_graticule_starts_hidden_and_toggles_on_its_own(app_state):
    """Hiding the major lines must not take the minor ones with it, or the two
    checkboxes describe one layer between them."""
    assert app_state.minor_graticule_visible is False
    assert app_state._scene.minor_graticule.visible is False

    app_state.toggle_minor_graticule()
    assert app_state.minor_graticule_visible is True
    assert app_state._scene.minor_graticule.visible is True

    app_state.toggle_graticule()
    assert app_state._scene.graticule.visible is False
    assert app_state._scene.minor_graticule.visible is True


# -- hover --------------------------------------------------------------------

def test_hovering_an_aircraft_notes_it_without_focusing_it(app_state):
    """Hovering asks what something is; focusing says which one the tool is about."""
    app_state.tracks.ingest(observation("AAA111"))
    app_state._scene.picked_icao = "AAA111"

    assert app_state.hover_at_screen(100.0, 200.0) == "AAA111"
    assert app_state.hovered_icao == "AAA111"
    assert app_state.hovered_track.icao_address == "AAA111"
    assert app_state.focus_icao is None


def test_hovering_empty_sky_clears_the_hover(app_state):
    app_state.tracks.ingest(observation("AAA111"))
    app_state._scene.picked_icao = "AAA111"
    app_state.hover_at_screen(100.0, 200.0)

    app_state._scene.picked_icao = None
    assert app_state.hover_at_screen(0.0, 0.0) is None
    assert app_state.hovered_icao is None
    assert app_state.hovered_track is None


def test_staying_over_the_same_aircraft_notifies_nobody(app_state):
    """This runs on every mouse-move, and the listener repaints the panels."""
    app_state.tracks.ingest(observation("AAA111"))
    app_state._scene.picked_icao = "AAA111"
    notifications = []
    app_state.add_listener(lambda _state: notifications.append(1))

    app_state.hover_at_screen(100.0, 200.0)
    assert len(notifications) == 1
    for _ in range(20):
        app_state.hover_at_screen(101.0, 201.0)
    assert len(notifications) == 1

    app_state._scene.picked_icao = None
    app_state.hover_at_screen(0.0, 0.0)
    assert len(notifications) == 2


def test_clearing_the_hover_is_silent_when_nothing_was_hovered(app_state):
    notifications = []
    app_state.add_listener(lambda _state: notifications.append(1))
    app_state.clear_hover()
    assert notifications == []


def test_an_aircraft_that_ages_out_stops_being_hovered(app_state):
    """The cursor has not moved, but what it was over is gone. Leaving the address
    behind would attribute the next aircraft's figures to the wrong callsign."""
    app_state.tracks.ingest(observation("AAA111"))
    app_state._scene.picked_icao = "AAA111"
    app_state.hover_at_screen(100.0, 200.0)

    assert app_state.drop_stale_tracks(now_s=10_000.0) == ["AAA111"]
    assert app_state.hovered_icao is None
    assert app_state.hovered_track is None


def test_traffic_and_trails_toggle_independently(app_state):
    app_state.toggle_traffic()
    assert app_state.traffic_visible is False
    assert app_state._scene.traffic.visible is False
    assert app_state._scene.trails.visible is True

    app_state.toggle_trails()
    assert app_state._scene.trails.visible is False
    app_state.toggle_traffic()
    assert app_state._scene.traffic.visible is True


def test_track_visuals_rebuild_when_data_or_focus_changes(app_state):
    """Glyph geometry follows the store, and the focus recolours one of them."""
    app_state.ingest_observations([observation("ABC123"), observation("DEF456")])
    assert app_state._scene.last_icao_addresses == ["ABC123", "DEF456"]

    app_state.set_focus("DEF456")
    assert app_state._scene.last_focus_icao == "DEF456"


def test_rebuilding_visuals_reapplies_the_camera(app_state):
    """A rebuild leaves the per-point colours unset, so the camera pass has to
    run again - otherwise new traffic is drawn fully transparent."""
    applications_before = app_state._camera_controller.camera_applications
    app_state.ingest_observations([observation("ABC123")])
    assert app_state._camera_controller.camera_applications > applications_before


def test_attached_modes_need_an_aircraft_to_attach_to(app_state):
    """Better than silently showing the global view under an OBLIQUE label."""
    for mode in (CameraMode.OBLIQUE, CameraMode.PILOT):
        with pytest.raises(ValueError):
            app_state.set_camera_mode(mode)
    assert app_state.camera_mode is CameraMode.GLOBAL


def test_camera_modes_switch_once_something_is_focused(app_state):
    app_state.ingest_observations([observation("ABC123")])
    app_state.set_focus("ABC123")

    app_state.set_camera_mode(CameraMode.OBLIQUE)
    assert app_state.camera_mode is CameraMode.OBLIQUE
    assert app_state._camera_controller.mode is CameraMode.OBLIQUE

    app_state.set_camera_mode(CameraMode.GLOBAL)
    assert app_state._camera_controller.mode is CameraMode.GLOBAL


def test_the_focused_aircrafts_pose_reaches_the_camera_on_every_report():
    """The attached views ride the aircraft, so a stale pose is a lagging view."""
    state = AppState(scene=FakeScene(), camera_controller=FakeCameraController(),
                     track_store=TrackStore())
    state.ingest_observations([observation("ABC123", 0.0)])
    state.set_focus("ABC123")
    assert state._camera_controller.focus_placement is not None

    state.ingest_observations([observation("ABC123", 1.0)])
    placement = state._camera_controller.focus_placement
    assert np.degrees(placement.latitude_rad) == pytest.approx(51.5)
    assert placement.height_m == pytest.approx(10_000.0)


def test_placement_is_none_with_nothing_focused(app_state):
    app_state.ingest_observations([observation("ABC123")])
    assert app_state.focus_placement() is None


def test_fly_to_goes_through_the_controller(app_state):
    app_state.fly_to(51.5, -0.12, 12_000.0)
    assert app_state._camera_controller.flights == [(51.5, -0.12, 12_000.0)]


def test_ingest_builds_up_tracks(app_state):
    app_state.ingest_observations([observation("ABC123", 0.0), observation("DEF456", 0.0)])
    app_state.ingest_observations([observation("ABC123", 1.0)])
    assert len(app_state.tracks) == 2
    assert len(app_state.tracks.get("ABC123").history) == 2


def test_losing_the_focused_aircraft_clears_the_focus(app_state):
    """An aircraft can leave coverage between a panel listing it and a click."""
    app_state.ingest_observations([observation("ABC123", 0.0), observation("DEF456", 95.0)])
    app_state.set_focus("ABC123")

    dropped = app_state.drop_stale_tracks(now_s=100.0, timeout_s=60.0)
    assert dropped == ["ABC123"]
    assert app_state.focus_icao is None
    assert "DEF456" in app_state.tracks


def test_dropping_an_unfocused_aircraft_leaves_the_focus_alone(app_state):
    app_state.ingest_observations([observation("ABC123", 0.0), observation("DEF456", 95.0)])
    app_state.set_focus("DEF456")
    app_state.drop_stale_tracks(now_s=100.0, timeout_s=60.0)
    assert app_state.focus_icao == "DEF456"


def test_dropping_nothing_notifies_nobody(app_state):
    app_state.ingest_observations([observation("ABC123", 95.0)])
    seen = []
    app_state.add_listener(seen.append)
    assert app_state.drop_stale_tracks(now_s=100.0, timeout_s=60.0) == []
    assert seen == []


@dataclass
class FakeSource:
    """Hands back a fixed batch on every poll, and counts how often it is built."""

    icao_address: str
    polls: int = 0

    def poll(self, time_s: float) -> list[TrackObservation]:
        self.polls += 1
        return [observation(self.icao_address, time_s)]


def two_source_state() -> tuple[AppState, dict[str, list[FakeSource]]]:
    """A state with two sources, and a record of every instance built."""
    built: dict[str, list[FakeSource]] = {"ALPHA": [], "BRAVO": []}

    def factory(name: str, icao_address: str):
        def build() -> FakeSource:
            source = FakeSource(icao_address)
            built[name].append(source)
            return source
        return build

    state = AppState(
        scene=FakeScene(),
        camera_controller=FakeCameraController(),
        source_factories={"ALPHA": factory("ALPHA", "AAA111"), "BRAVO": factory("BRAVO", "BBB222")},
    )
    return state, built


def test_the_first_source_is_selected_on_construction():
    state, built = two_source_state()
    assert state.available_source_names == ["ALPHA", "BRAVO"]
    assert state.active_source_name == "ALPHA"
    assert len(built["ALPHA"]) == 1


def test_polling_ingests_from_the_active_source():
    state, _ = two_source_state()
    state.pump_source()
    state.pump_source()
    assert len(state.tracks) == 1
    assert "AAA111" in state.tracks


def test_switching_source_discards_the_previous_picture():
    """Two feeds are two pictures of the world; blending them invents aircraft."""
    state, _ = two_source_state()
    state.pump_source()
    state.set_focus("AAA111")

    state.set_source("BRAVO")
    assert len(state.tracks) == 0
    assert state.focus_icao is None

    state.pump_source()
    assert "BBB222" in state.tracks
    assert "AAA111" not in state.tracks


def test_returning_to_a_source_starts_it_fresh():
    """Factories, not instances: a replay rewinds instead of resuming."""
    state, built = two_source_state()
    state.set_source("BRAVO")
    state.set_source("ALPHA")
    assert len(built["ALPHA"]) == 2


def test_selecting_the_active_source_again_does_nothing():
    state, built = two_source_state()
    state.pump_source()
    seen = []
    state.add_listener(seen.append)
    state.set_source("ALPHA")
    assert seen == []
    assert len(built["ALPHA"]) == 1
    assert len(state.tracks) == 1


def test_an_unknown_source_raises():
    state, _ = two_source_state()
    with pytest.raises(KeyError):
        state.set_source("NOPE")
    assert state.active_source_name == "ALPHA"


def test_a_state_with_no_sources_polls_quietly(app_state):
    assert app_state.available_source_names == []
    assert app_state.active_source_name is None
    assert app_state.pump_source() == []


def test_a_quiet_poll_notifies_nobody():
    """The poll timer runs at 10 Hz; a silent source must not repaint anything."""
    state = AppState(
        scene=FakeScene(),
        camera_controller=FakeCameraController(),
        source_factories={"QUIET": lambda: SimpleNamespace(poll=lambda time_s: [])},
    )
    seen = []
    state.add_listener(seen.append)
    state.pump_source()
    assert seen == []


def test_the_command_layer_pulls_in_no_vtk_or_qt():
    """The payoff, checked in a clean interpreter: importing the command layer
    must not drag in anything that needs a display, or the headless test path
    quietly stops being headless."""
    probe = (
        "import sys; import globe_vis.app.state; "
        "print([name for name in sys.modules "
        "if name.split('.')[0] in ('vtk', 'vtkmodules', 'pyvista', 'PySide6')])"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True, text=True, check=True,
    )
    assert completed.stdout.strip() == "[]"


@dataclass
class FakeLayers:
    """Records rebases without needing a render window."""

    rebases: list[tuple[float, float, float]] = field(default_factory=list)

    def rebase(self, latitude_rad: float, longitude_rad: float, height_m: float = 0.0) -> None:
        self.rebases.append((latitude_rad, longitude_rad, height_m))


def focused_state() -> tuple[AppState, FakeLayers]:
    """A state whose controller carries layers, as the real one does."""
    controller = FakeCameraController()
    layers = FakeLayers()
    controller.layers = layers
    state = AppState(scene=FakeScene(), camera_controller=controller, track_store=TrackStore())
    return state, layers


def test_focusing_rebases_the_local_frame_under_the_aircraft():
    state, layers = focused_state()
    state.ingest_observations([observation("ABC123")])
    state.set_focus("ABC123")

    assert len(layers.rebases) == 1
    latitude_rad, longitude_rad, height_m = layers.rebases[0]
    assert np.degrees(latitude_rad) == pytest.approx(51.5)
    assert np.degrees(longitude_rad) == pytest.approx(-0.12)
    assert height_m == pytest.approx(10_000.0)


def test_the_frame_is_rebased_on_focus_change_and_nothing_else():
    """Invariant: not per frame, not on a distance threshold. Position reports
    for the focused aircraft keep arriving and must not move the origin."""
    state, layers = focused_state()
    state.ingest_observations([observation("ABC123", 0.0)])
    state.set_focus("ABC123")
    for time_s in range(1, 6):
        state.ingest_observations([observation("ABC123", float(time_s))])
    assert len(layers.rebases) == 1

    state.ingest_observations([observation("DEF456", 6.0)])
    state.set_focus("DEF456")
    assert len(layers.rebases) == 2


def test_clearing_the_focus_leaves_the_frame_where_it_is():
    """Nothing to centre on, and rebasing to an arbitrary origin would just
    invalidate every transform for no gain."""
    state, layers = focused_state()
    state.ingest_observations([observation("ABC123")])
    state.set_focus("ABC123")
    state.clear_focus()
    assert len(layers.rebases) == 1
