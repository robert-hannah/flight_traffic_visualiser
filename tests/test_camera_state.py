from __future__ import annotations

import numpy as np
import pytest

from globe_vis.cameras.state import (
    MAX_ALTITUDE_RADII,
    MAX_CAMERA_LATITUDE_DEG,
    MIN_ALTITUDE_RADII,
    ZOOM_STEP_PER_NOTCH,
    GlobeCameraState,
)
from globe_vis.geodesy.wgs84 import WGS84_SEMI_MAJOR_AXIS_M


def test_direction_is_a_unit_vector_pointing_at_the_sub_camera_point():
    state = GlobeCameraState(latitude_deg=0.0, longitude_deg=0.0)
    assert state.direction_unit() == pytest.approx([1.0, 0.0, 0.0], abs=1.0e-12)

    state = GlobeCameraState(latitude_deg=90.0, longitude_deg=45.0)
    assert state.direction_unit() == pytest.approx([0.0, 0.0, 1.0], abs=1.0e-12)

    state = GlobeCameraState(latitude_deg=-37.0, longitude_deg=144.0)
    assert np.linalg.norm(state.direction_unit()) == pytest.approx(1.0, abs=1.0e-12)


def test_distance_from_centre_is_altitude_above_the_local_surface():
    at_equator = GlobeCameraState(latitude_deg=0.0, altitude_radii=2.0)
    assert at_equator.surface_radius_radii == pytest.approx(1.0)
    assert at_equator.distance_from_centre_radii == pytest.approx(3.0)


def test_altitude_is_measured_from_the_surface_below_not_a_fixed_radius():
    """The poles sit 21 km inside the equator, so a fixed radius would make 12 km
    over London mean 34 km over London."""
    cruise_altitude_radii = 12_000.0 / WGS84_SEMI_MAJOR_AXIS_M
    over_london = GlobeCameraState(latitude_deg=51.5, altitude_radii=cruise_altitude_radii)
    height_above_surface_km = (
        (over_london.distance_from_centre_radii - over_london.surface_radius_radii)
        * WGS84_SEMI_MAJOR_AXIS_M / 1000.0
    )
    assert height_above_surface_km == pytest.approx(12.0)
    # And the surface there really is well inside the equatorial radius.
    assert (1.0 - over_london.surface_radius_radii) * WGS84_SEMI_MAJOR_AXIS_M > 10_000.0


def test_surface_radius_falls_from_equator_to_pole():
    radii = [GlobeCameraState(latitude_deg=lat).surface_radius_radii for lat in (0.0, 45.0, 85.0)]
    assert radii == sorted(radii, reverse=True)


def test_altitude_reports_in_kilometres():
    state = GlobeCameraState(altitude_radii=10_000_000.0 / WGS84_SEMI_MAJOR_AXIS_M)
    assert state.altitude_km == pytest.approx(10_000.0)


def test_clamp_keeps_the_camera_off_the_poles():
    state = GlobeCameraState(latitude_deg=120.0)
    state.clamp()
    assert state.latitude_deg == pytest.approx(MAX_CAMERA_LATITUDE_DEG)

    state = GlobeCameraState(latitude_deg=-120.0)
    state.clamp()
    assert state.latitude_deg == pytest.approx(-MAX_CAMERA_LATITUDE_DEG)


def test_clamp_wraps_longitude_rather_than_limiting_it():
    """Dragging west past the antimeridian must keep going, not stop."""
    state = GlobeCameraState(longitude_deg=-190.0)
    state.clamp()
    assert state.longitude_deg == pytest.approx(170.0)

    # The interval is half-open at +180, so a wrap lands on the western side.
    state = GlobeCameraState(longitude_deg=540.0)
    state.clamp()
    assert state.longitude_deg == pytest.approx(-180.0)


def test_clamp_bounds_altitude_at_both_ends():
    state = GlobeCameraState(altitude_radii=1.0e-9)
    state.clamp()
    assert state.altitude_radii == pytest.approx(MIN_ALTITUDE_RADII)

    state = GlobeCameraState(altitude_radii=1.0e6)
    state.clamp()
    assert state.altitude_radii == pytest.approx(MAX_ALTITUDE_RADII)


def test_one_notch_zooms_by_the_step():
    state = GlobeCameraState(altitude_radii=1.0)
    state.zoom_by_notches(1.0)
    assert state.altitude_radii == pytest.approx(1.0 / ZOOM_STEP_PER_NOTCH)

    state = GlobeCameraState(altitude_radii=1.0)
    state.zoom_by_notches(-1.0)
    assert state.altitude_radii == pytest.approx(ZOOM_STEP_PER_NOTCH)


def test_fractional_notches_zoom_proportionally():
    """A trackpad sends fractions of a notch; rounding them is what makes zoom
    feel stepped, so half a notch must be half the step in log terms."""
    state = GlobeCameraState(altitude_radii=1.0)
    state.zoom_by_notches(0.5)
    assert state.altitude_radii == pytest.approx(ZOOM_STEP_PER_NOTCH**-0.5)

    halved_twice = GlobeCameraState(altitude_radii=1.0)
    halved_twice.zoom_by_notches(0.5)
    halved_twice.zoom_by_notches(0.5)
    assert halved_twice.altitude_radii == pytest.approx(1.0 / ZOOM_STEP_PER_NOTCH)


def test_zoom_is_geometric_so_it_feels_the_same_at_any_altitude():
    high = GlobeCameraState(altitude_radii=10.0)
    low = GlobeCameraState(altitude_radii=0.01)
    high.zoom_by_notches(1.0)
    low.zoom_by_notches(1.0)
    assert high.altitude_radii / 10.0 == pytest.approx(low.altitude_radii / 0.01)


def test_zoom_respects_the_altitude_limits():
    state = GlobeCameraState(altitude_radii=MIN_ALTITUDE_RADII)
    state.zoom_by_notches(50.0)
    assert state.altitude_radii == pytest.approx(MIN_ALTITUDE_RADII)


def test_visible_arc_shrinks_as_the_camera_descends():
    high = GlobeCameraState(altitude_radii=3.0).half_visible_arc_rad()
    low = GlobeCameraState(altitude_radii=1.6e-3).half_visible_arc_rad()
    assert low < high
    # At 10 km the viewport covers a few kilometres of ground, not degrees of arc.
    assert np.degrees(low) < 1.0
