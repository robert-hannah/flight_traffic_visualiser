from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv

from globe_vis.cameras.derive import ViewGeometry
from globe_vis.data.track import TrackObservation, TrackPoint, TrackStore
from globe_vis.geodesy.horizon import mutual_visibility_cosine
from globe_vis.geodesy.wgs84 import WGS84_SEMI_MAJOR_AXIS_M, metres_to_radii
from globe_vis.scene.traffic import (
    SYMBOL_TRIANGLES,
    SYMBOL_VERTEX_COUNT,
    TrafficGlyphs,
    local_tangent_axes,
)
from globe_vis.scene.trails import TRAIL_TAIL_ALPHA_FRACTION, Trails

CRUISE_ALTITUDE_M = 10_000.0
OVER_LONDON = (51.5, -0.12)
VIEWPORT_HEIGHT_PX = 900


@pytest.fixture
def plotter() -> pv.Plotter:
    """An off-screen plotter. Meshes and mappers are built without a window."""
    plotter = pv.Plotter(off_screen=True)
    yield plotter
    plotter.close()


def view_from(direction_unit=(1.0, 0.0, 0.0), distance_radii: float = 4.0,
              vertical_fov_deg: float = 30.0) -> ViewGeometry:
    """A view looking at the earth's centre from along `direction_unit`."""
    direction_unit = np.array(direction_unit, dtype=float)
    direction_unit /= np.linalg.norm(direction_unit)
    half_fov_rad = np.radians(vertical_fov_deg) * 0.5
    return ViewGeometry(
        camera_position_radii=distance_radii * direction_unit,
        camera_direction_unit=direction_unit,
        # Looking back at the earth's centre.
        view_direction_unit=-direction_unit,
        distance_from_centre_radii=distance_radii,
        surface_radius_radii=1.0,
        radii_per_pixel_at_unit_range=2.0 * np.tan(half_fov_rad) / VIEWPORT_HEIGHT_PX,
    )


def store_with(*aircraft: tuple[str, float, float], report_count: int = 1,
               ground_track_deg: float = 90.0) -> TrackStore:
    """A store holding each (icao, latitude_deg, longitude_deg) with a history."""
    store = TrackStore()
    for index in range(report_count):
        for icao_address, latitude_deg, longitude_deg in aircraft:
            store.ingest(TrackObservation(
                icao_address=icao_address,
                point=TrackPoint(
                    time_ms=float(index),
                    latitude_deg=latitude_deg,
                    # Drift east so a trail has length rather than being a point.
                    longitude_deg=longitude_deg + index * 0.05,
                    altitude_m=CRUISE_ALTITUDE_M,
                    ground_track_deg=ground_track_deg,
                ),
            ))
    return store


def symbol_vertices(glyphs: TrafficGlyphs, index: int) -> np.ndarray:
    """The vertices belonging to one aircraft's symbol."""
    start = index * SYMBOL_VERTEX_COUNT
    return glyphs.mesh.points[start:start + SYMBOL_VERTEX_COUNT]


# -- visibility ---------------------------------------------------------------

def test_mutual_visibility_reaches_further_than_a_ground_horizon():
    """An aircraft at altitude stays in sight past the point where the ground
    under it has gone over the limb - culling against the surface clips early."""
    camera_distance = 1.0 + metres_to_radii(12_000_000.0)
    aircraft_distance = 1.0 + metres_to_radii(CRUISE_ALTITUDE_M)
    assert (mutual_visibility_cosine(camera_distance, aircraft_distance)
            < mutual_visibility_cosine(camera_distance, 1.0))


def test_mutual_visibility_of_two_surface_points_is_the_plain_horizon():
    camera_distance = 2.0
    assert mutual_visibility_cosine(camera_distance, 1.0) == pytest.approx(
        np.cos(np.arccos(1.0 / camera_distance))
    )


# -- symbol geometry ----------------------------------------------------------

def test_the_symbol_template_is_a_closed_set_of_triangles():
    assert SYMBOL_TRIANGLES.max() < SYMBOL_VERTEX_COUNT
    assert SYMBOL_TRIANGLES.shape[1] == 3


def test_tangent_axes_are_orthonormal_and_lie_on_the_surface():
    positions = np.array([[4.0, 0.0, 0.0], [0.0, 3.0, 1.0]])
    forward, right = local_tangent_axes(positions, np.radians([0.0, 45.0]))

    assert np.linalg.norm(forward, axis=1) == pytest.approx([1.0, 1.0])
    assert np.linalg.norm(right, axis=1) == pytest.approx([1.0, 1.0])
    assert np.sum(forward * right, axis=1) == pytest.approx([0.0, 0.0], abs=1.0e-12)
    # Both lie in the tangent plane, so neither has a component along local up.
    up_unit = positions / np.linalg.norm(positions, axis=1, keepdims=True)
    assert np.sum(forward * up_unit, axis=1) == pytest.approx([0.0, 0.0], abs=1.0e-12)


def test_a_northbound_aircraft_points_north():
    """Heading 0 puts the nose along local north."""
    position = np.array([[1.0, 0.0, 0.0]])
    forward, _ = local_tangent_axes(position, np.array([0.0]))
    assert forward[0] == pytest.approx([0.0, 0.0, 1.0], abs=1.0e-12)


def test_an_eastbound_aircraft_points_east():
    position = np.array([[1.0, 0.0, 0.0]])
    forward, _ = local_tangent_axes(position, np.radians([90.0]))
    assert forward[0] == pytest.approx([0.0, 1.0, 0.0], abs=1.0e-12)


def test_tangent_axes_survive_the_pole():
    """Every direction is south from there, so it just has to not divide by zero."""
    forward, right = local_tangent_axes(np.array([[0.0, 0.0, 1.0]]), np.array([0.0]))
    assert np.isfinite(forward).all() and np.isfinite(right).all()
    assert np.linalg.norm(forward[0]) == pytest.approx(1.0)


def test_each_aircraft_gets_a_full_symbol(plotter):
    glyphs = TrafficGlyphs(plotter)
    glyphs.set_tracks(store_with(("AAA111", *OVER_LONDON), ("BBB222", 40.0, -74.0)))
    glyphs.update_for_camera(view_from())
    assert glyphs.aircraft_count == 2
    assert glyphs.mesh.n_points == 2 * SYMBOL_VERTEX_COUNT
    assert glyphs.mesh.n_faces_strict == 2 * len(SYMBOL_TRIANGLES)


def test_symbols_hold_a_constant_size_on_screen(plotter):
    """The whole point of the change: a symbol must not shrink as you zoom in."""
    glyphs = TrafficGlyphs(plotter)
    glyphs.set_tracks(store_with(("AAA111", 0.0, 0.0)))

    apparent_sizes_px = []
    for distance_radii in (1.05, 1.5, 4.0, 12.0):
        view = view_from(distance_radii=distance_radii)
        glyphs.update_for_camera(view)
        vertices = symbol_vertices(glyphs, 0)
        world_size = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
        range_radii = np.linalg.norm(vertices.mean(axis=0) - view.camera_position_radii)
        apparent_sizes_px.append(world_size / (view.radii_per_pixel_at_unit_range * range_radii))

    assert apparent_sizes_px == pytest.approx([apparent_sizes_px[0]] * 4, rel=0.02)


def test_the_symbol_is_about_the_requested_length(plotter):
    glyphs = TrafficGlyphs(plotter, symbol_length_px=22.0)
    glyphs.set_tracks(store_with(("AAA111", 0.0, 0.0)))
    view = view_from(distance_radii=4.0)
    glyphs.update_for_camera(view)

    vertices = symbol_vertices(glyphs, 0)
    range_radii = np.linalg.norm(vertices.mean(axis=0) - view.camera_position_radii)
    nose_to_tail_px = (
        np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
        / (view.radii_per_pixel_at_unit_range * range_radii)
    )
    # The bounding diagonal spans span as well as length, so allow the wings.
    assert 22.0 <= nose_to_tail_px <= 34.0


def test_symbols_sit_at_the_reported_altitude(plotter):
    glyphs = TrafficGlyphs(plotter)
    glyphs.set_tracks(store_with(("AAA111", 0.0, 0.0)))
    # Close in, where the symbol is a few km across. Further out it is hundreds
    # of km wide by design, and its wingtips then sit measurably above the
    # aircraft simply because the tangent plane leaves the curved surface.
    glyphs.update_for_camera(view_from(distance_radii=1.05))

    # On the equator the surface is exactly one radius out.
    centre_radii = np.linalg.norm(symbol_vertices(glyphs, 0).mean(axis=0))
    assert (centre_radii - 1.0) * WGS84_SEMI_MAJOR_AXIS_M == pytest.approx(
        CRUISE_ALTITUDE_M, abs=50.0
    )


def test_the_symbol_lies_flat_on_the_globe(plotter):
    """A plan-view symbol standing on edge would be unreadable, so every vertex
    stays within its own altitude give or take the symbol's size."""
    glyphs = TrafficGlyphs(plotter)
    glyphs.set_tracks(store_with(("AAA111", 0.0, 0.0)))
    glyphs.update_for_camera(view_from(distance_radii=1.05))

    vertices = symbol_vertices(glyphs, 0)
    radii = np.linalg.norm(vertices, axis=1)
    assert radii.max() - radii.min() < 1.0e-4


def test_the_focused_aircraft_is_recoloured_and_enlarged(plotter):
    glyphs = TrafficGlyphs(plotter)
    tracks = store_with(("AAA111", 0.0, 0.0), ("BBB222", 0.0, 0.5))
    view = view_from()

    glyphs.set_tracks(tracks)
    glyphs.update_for_camera(view)
    unfocused_extent = np.ptp(symbol_vertices(glyphs, 1), axis=0)

    glyphs.set_tracks(tracks, focus_icao="BBB222")
    glyphs.update_for_camera(view)
    focused_extent = np.ptp(symbol_vertices(glyphs, 1), axis=0)

    assert np.all(focused_extent > unfocused_extent)
    colours = glyphs.mesh["rgba"][:, :3]
    assert tuple(colours[0]) == tuple(glyphs.colour)
    assert tuple(colours[SYMBOL_VERTEX_COUNT]) == tuple(glyphs.focus_colour)


def test_symbols_hide_over_the_horizon(plotter):
    glyphs = TrafficGlyphs(plotter)
    glyphs.set_tracks(store_with(("NEAR01", 0.0, 0.0), ("FAR001", 0.0, 180.0)))
    glyphs.update_for_camera(view_from())

    alpha = glyphs.mesh["rgba"][:, 3]
    assert alpha[0] == 255
    assert alpha[SYMBOL_VERTEX_COUNT] == 0


def test_symbols_survive_an_empty_store(plotter):
    """PyVista forbids empty point arrays, so nothing-to-draw is a transparent
    placeholder rather than an empty mesh - and it must stay invisible."""
    glyphs = TrafficGlyphs(plotter)
    glyphs.set_tracks(TrackStore())
    glyphs.update_for_camera(view_from())
    assert glyphs.aircraft_count == 0
    assert glyphs.mesh.n_faces_strict == 0
    assert glyphs.mesh["rgba"][:, 3].max() == 0


def test_symbols_shrink_back_when_traffic_disappears(plotter):
    """Rebuilt wholesale each update, so a vanished aircraft leaves nothing."""
    glyphs = TrafficGlyphs(plotter)
    glyphs.set_tracks(store_with(("AAA111", 0.0, 0.0), ("BBB222", 0.0, 1.0)))
    glyphs.update_for_camera(view_from())
    glyphs.set_tracks(store_with(("AAA111", 0.0, 0.0)))
    glyphs.update_for_camera(view_from())
    assert glyphs.mesh.n_points == SYMBOL_VERTEX_COUNT


# -- trails -------------------------------------------------------------------

def test_trails_build_one_polyline_per_aircraft(plotter):
    trails = Trails(plotter)
    trails.set_tracks(store_with(("AAA111", *OVER_LONDON), ("BBB222", 40.0, -74.0),
                                 report_count=10))
    assert trails.mesh.n_lines == 2
    assert trails.mesh.n_points == 20


def test_a_track_too_short_to_draw_has_no_trail(plotter):
    """One point is not a line, and VTK will not thank you for pretending."""
    trails = Trails(plotter)
    trails.set_tracks(store_with(("AAA111", *OVER_LONDON), report_count=1))
    assert trails.mesh.n_lines == 0


def test_trails_fade_from_the_tail_to_the_aircraft(plotter):
    trails = Trails(plotter)
    trails.set_tracks(store_with(("AAA111", 0.0, 0.0), report_count=10))
    trails.update_for_camera(view_from())

    alpha = trails.mesh["rgba"][:, 3]
    assert alpha[-1] > alpha[0]
    assert list(alpha) == sorted(alpha)


def test_the_tail_stays_visible_rather_than_fading_to_nothing(plotter):
    """From orbit a whole trail is only a few pixels long, so a tail that fades
    to zero takes the trail with it."""
    trails = Trails(plotter)
    trails.set_tracks(store_with(("AAA111", 0.0, 0.0), report_count=10))
    trails.update_for_camera(view_from())

    alpha = trails.mesh["rgba"][:, 3]
    assert alpha[0] > 0
    assert alpha[0] == pytest.approx(alpha[-1] * TRAIL_TAIL_ALPHA_FRACTION, rel=0.05)


def test_trails_never_reach_full_opacity(plotter):
    """Supporting information: they stay under the symbols in weight."""
    trails = Trails(plotter)
    trails.set_tracks(store_with(("AAA111", 0.0, 0.0), report_count=10))
    trails.update_for_camera(view_from())
    assert trails.mesh["rgba"][:, 3].max() < 255


def test_trails_hide_over_the_horizon(plotter):
    trails = Trails(plotter)
    trails.set_tracks(store_with(("FAR001", 0.0, 180.0), report_count=10))
    trails.update_for_camera(view_from())
    assert trails.mesh["rgba"][:, 3].max() == 0


def test_trails_survive_an_empty_store(plotter):
    trails = Trails(plotter)
    trails.set_tracks(TrackStore())
    trails.update_for_camera(view_from())
    assert trails.mesh.n_lines == 0
    assert trails.mesh["rgba"][:, 3].max() == 0
