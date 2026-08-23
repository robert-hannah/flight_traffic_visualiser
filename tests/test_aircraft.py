from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv

from globe_vis.cameras.derive import ViewGeometry
from globe_vis.data.track import TrackObservation, TrackPoint, TrackStore
from globe_vis.geodesy.frames import NedFrame
from globe_vis.geodesy.wgs84 import WGS84_SEMI_MAJOR_AXIS_M, geodetic_to_ecef_m, metres_to_radii
from globe_vis.scene.aircraft import (
    DEFAULT_LENGTH_M,
    DEFAULT_SPAN_M,
    AircraftActors,
    build_airframe,
    placement_from_track,
)
from globe_vis.scene.layers import RenderLayers
from globe_vis.scene.traffic import SYMBOL_LENGTH_PX

FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG = 51.5, -0.12
CRUISE_ALTITUDE_M = 10_000.0
VIEWPORT_HEIGHT_PX = 900


@pytest.fixture
def layers() -> RenderLayers:
    """A local layer over London, on an off-screen plotter."""
    plotter = pv.Plotter(off_screen=True)
    yield RenderLayers(plotter, ned_frame=NedFrame(
        np.radians(FRAME_LATITUDE_DEG), np.radians(FRAME_LONGITUDE_DEG), 0.0
    ))
    plotter.close()


def store_with(*aircraft: tuple[str, float, float], report_count: int = 2) -> TrackStore:
    """A store holding each (icao, latitude_deg, longitude_deg) at cruise."""
    store = TrackStore()
    for index in range(report_count):
        for icao_address, latitude_deg, longitude_deg in aircraft:
            store.ingest(TrackObservation(
                icao_address=icao_address,
                point=TrackPoint(
                    time_ms=float(index),
                    latitude_deg=latitude_deg,
                    longitude_deg=longitude_deg + index * 0.01,
                    altitude_m=CRUISE_ALTITUDE_M,
                    ground_track_deg=90.0,
                    ground_speed_mps=230.0,
                ),
            ))
    return store


def view_from(range_m: float) -> ViewGeometry:
    """A camera that far from the frame origin, looking at it."""
    origin_radii = metres_to_radii(geodetic_to_ecef_m(
        np.radians(FRAME_LATITUDE_DEG), np.radians(FRAME_LONGITUDE_DEG), CRUISE_ALTITUDE_M
    )[0])
    direction_unit = origin_radii / np.linalg.norm(origin_radii)
    camera_position_radii = origin_radii + metres_to_radii(range_m) * direction_unit
    half_fov_rad = np.radians(30.0) * 0.5
    return ViewGeometry(
        camera_position_radii=camera_position_radii,
        camera_direction_unit=direction_unit,
        # Looking back down at the frame origin.
        view_direction_unit=-direction_unit,
        distance_from_centre_radii=float(np.linalg.norm(camera_position_radii)),
        surface_radius_radii=1.0,
        radii_per_pixel_at_unit_range=2.0 * np.tan(half_fov_rad) / VIEWPORT_HEIGHT_PX,
    )


# -- the airframe itself ------------------------------------------------------

def test_the_airframe_is_built_about_its_own_origin():
    """The invariant the whole local layer exists to protect: no vertex carries a
    position on the earth, only a position on the aeroplane."""
    airframe = build_airframe()
    assert np.abs(airframe.points).max() < DEFAULT_SPAN_M


def test_the_airframe_has_the_dimensions_it_was_asked_for():
    airframe = build_airframe(length_m=70.0, span_m=60.0)
    extent = np.ptp(airframe.points, axis=0)
    assert extent[0] == pytest.approx(70.0, rel=0.05)
    assert extent[1] == pytest.approx(60.0, rel=0.01)


def test_the_fin_stands_up_not_down():
    """Body z is DOWN, so a fin that went positive would hang below the tail."""
    airframe = build_airframe()
    extent = np.ptp(airframe.points, axis=0)
    lowest_z = airframe.points[:, 2].min()
    assert lowest_z < -0.1 * DEFAULT_LENGTH_M
    # And the fin is the tallest thing on it, so it dominates the z extent.
    assert extent[2] == pytest.approx(-lowest_z, rel=0.35)


def test_the_nose_points_forward():
    airframe = build_airframe()
    assert airframe.points[:, 0].max() == pytest.approx(DEFAULT_LENGTH_M * 0.5, rel=0.05)


# -- placement ----------------------------------------------------------------

def test_a_track_becomes_a_placement():
    store = store_with(("ABC123", 51.5, -0.12))
    placement = placement_from_track(store.get("ABC123"))
    assert np.degrees(placement.latitude_rad) == pytest.approx(51.5)
    assert placement.height_m == pytest.approx(CRUISE_ALTITUDE_M)
    assert np.degrees(placement.heading_rad) == pytest.approx(90.0)


def test_nearby_aircraft_get_an_airframe(layers):
    actors = AircraftActors(layers)
    actors.set_tracks(store_with(("ABC123", FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG)))
    assert len(actors._actors) == 1


def test_distant_aircraft_stay_symbols(layers):
    """Layer 1 clears depth, so a far-side airframe would draw through the earth."""
    actors = AircraftActors(layers)
    actors.set_tracks(store_with(
        ("NEAR01", FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG),
        ("FAR001", -33.9, 151.2),
    ))
    assert set(actors._actors) == {"NEAR01"}


def test_every_airframe_shares_one_mesh(layers):
    """Sharing is what makes it structurally impossible for a world position to
    reach a vertex array, and what makes a fleet cheap."""
    actors = AircraftActors(layers)
    actors.set_tracks(store_with(
        ("AAA111", FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG),
        ("BBB222", FRAME_LATITUDE_DEG + 0.05, FRAME_LONGITUDE_DEG),
    ))
    mappers = {actor.GetMapper() for actor in actors._actors.values()}
    assert len(mappers) == 1


def test_no_actor_on_the_local_layer_holds_a_world_position(layers):
    """The Step 7 criterion, checked over every actor the layer holds."""
    actors = AircraftActors(layers)
    actors.set_tracks(store_with(
        ("AAA111", FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG),
        ("BBB222", FRAME_LATITUDE_DEG + 0.05, FRAME_LONGITUDE_DEG + 0.05),
    ))

    collection = layers.local_renderer.GetActors()
    collection.InitTraversal()
    checked = 0
    for _ in range(collection.GetNumberOfItems()):
        actor = collection.GetNextActor()
        points = pv.wrap(actor.GetMapper().GetInput()).points
        # Body-frame metres: nothing further from the origin than the aeroplane.
        assert np.abs(points).max() < 100.0
        # Position lives in the transform, where it is composed in double precision.
        assert actor.GetUserMatrix() is not None
        checked += 1
    assert checked == 2


def test_placement_puts_the_aircraft_at_its_reported_position(layers):
    store = store_with(("ABC123", FRAME_LATITUDE_DEG + 0.05, FRAME_LONGITUDE_DEG))
    actors = AircraftActors(layers)
    actors.set_tracks(store)

    matrix = actors._actors["ABC123"].GetUserMatrix()
    local_m = np.array([matrix.GetElement(row, 3) for row in range(3)])
    recovered_ecef_m = layers.ned_frame.ned_to_ecef_m(local_m)[0]

    latest = store.get("ABC123").latest
    expected_ecef_m = geodetic_to_ecef_m(
        np.radians(latest.latitude_deg), np.radians(latest.longitude_deg), latest.altitude_m
    )[0]
    assert recovered_ecef_m == pytest.approx(expected_ecef_m, abs=1.0e-6)


def test_an_aircraft_that_leaves_range_loses_its_airframe(layers):
    actors = AircraftActors(layers)
    actors.set_tracks(store_with(("ABC123", FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG)))
    assert len(actors._actors) == 1

    actors.set_tracks(store_with(("ABC123", -33.9, 151.2)))
    assert actors._actors == {}
    assert layers.local_renderer.GetActors().GetNumberOfItems() == 0


def test_a_moving_aircraft_reuses_its_actor(layers):
    """Rebuilding actors every report would churn VTK for no reason."""
    actors = AircraftActors(layers)
    actors.set_tracks(store_with(("ABC123", FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG)))
    first = actors._actors["ABC123"]
    actors.set_tracks(store_with(("ABC123", FRAME_LATITUDE_DEG + 0.01, FRAME_LONGITUDE_DEG)))
    assert actors._actors["ABC123"] is first


# -- swapping between symbol and geometry -------------------------------------

def test_an_airframe_is_drawn_only_once_it_beats_the_symbol(layers):
    """Below the crossover the symbol carries the information better, so neither
    representation is ever the worse one on screen."""
    actors = AircraftActors(layers)
    actors.set_tracks(store_with(("ABC123", FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG)))

    actors.update_for_camera(view_from(range_m=300.0))
    assert actors.drawn_icao_addresses == frozenset({"ABC123"})
    assert actors._actors["ABC123"].GetVisibility() == 1

    actors.update_for_camera(view_from(range_m=200_000.0))
    assert actors.drawn_icao_addresses == frozenset()
    assert actors._actors["ABC123"].GetVisibility() == 0


def test_the_crossover_is_where_the_two_are_the_same_size(layers):
    """Pins the swap to the symbol's own size rather than an arbitrary range."""
    actors = AircraftActors(layers)
    actors.set_tracks(store_with(("ABC123", FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG)))

    # Both sides are lengths over the same pixel scale, so the earth's radius
    # cancels: range = length / (pixels * radii-per-pixel-at-unit-range).
    view = view_from(range_m=1.0)
    crossover_range_m = DEFAULT_LENGTH_M / (
        SYMBOL_LENGTH_PX * view.radii_per_pixel_at_unit_range
    )
    assert crossover_range_m == pytest.approx(2_900.0, rel=0.05)

    actors.update_for_camera(view_from(range_m=crossover_range_m * 0.9))
    assert actors.drawn_icao_addresses == frozenset({"ABC123"})
    actors.update_for_camera(view_from(range_m=crossover_range_m * 1.1))
    assert actors.drawn_icao_addresses == frozenset()


def test_hiding_traffic_hides_the_airframes_too(layers):
    actors = AircraftActors(layers)
    actors.set_tracks(store_with(("ABC123", FRAME_LATITUDE_DEG, FRAME_LONGITUDE_DEG)))
    actors.update_for_camera(view_from(range_m=300.0))

    actors.set_visible(False)
    assert actors._actors["ABC123"].GetVisibility() == 0
    assert actors.drawn_icao_addresses == frozenset()

    actors.set_visible(True)
    actors.update_for_camera(view_from(range_m=300.0))
    assert actors._actors["ABC123"].GetVisibility() == 1
