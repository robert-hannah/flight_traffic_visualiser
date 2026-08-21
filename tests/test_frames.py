from __future__ import annotations

import numpy as np
import pytest

from globe_vis.geodesy.frames import (
    DOWN_INDEX,
    EAST_INDEX,
    NORTH_INDEX,
    NedFrame,
    body_to_ned_rotation,
    ned_basis,
    placement_matrix,
)
from globe_vis.geodesy.wgs84 import geodetic_to_ecef_m

# Body axes, as columns of the body-to-NED rotation.
NOSE, RIGHT_WING, BELLY = 0, 1, 2


def test_basis_is_a_right_handed_orthonormal_frame():
    basis = ned_basis(np.radians(37.0), np.radians(-122.0))
    assert basis.T @ basis == pytest.approx(np.eye(3), abs=1.0e-12)
    assert np.linalg.det(basis) == pytest.approx(1.0, abs=1.0e-12)


def test_basis_at_the_origin_of_the_graticule():
    basis = ned_basis(0.0, 0.0)
    assert basis[:, NORTH_INDEX] == pytest.approx([0.0, 0.0, 1.0], abs=1.0e-12)
    assert basis[:, EAST_INDEX] == pytest.approx([0.0, 1.0, 0.0], abs=1.0e-12)
    # Down at the equator on the prime meridian points back at the earth's centre.
    assert basis[:, DOWN_INDEX] == pytest.approx([-1.0, 0.0, 0.0], abs=1.0e-12)


def test_down_is_the_inward_ellipsoid_normal_not_the_direction_to_the_centre():
    latitude_rad, longitude_rad = np.radians(45.0), np.radians(10.0)
    surface_m = geodetic_to_ecef_m(latitude_rad, longitude_rad)[0]
    raised_m = geodetic_to_ecef_m(latitude_rad, longitude_rad, 1000.0)[0]

    down = ned_basis(latitude_rad, longitude_rad)[:, DOWN_INDEX]
    assert down == pytest.approx(-(raised_m - surface_m) / 1000.0, abs=1.0e-9)
    # The geocentric direction differs by the deflection of the vertical.
    geocentric_inward = -surface_m / np.linalg.norm(surface_m)
    assert np.dot(down, geocentric_inward) < 1.0 - 1.0e-9


def test_east_is_horizontal_everywhere():
    """East always lies in the equatorial plane, so it has no z component."""
    for latitude_deg in (-80.0, -10.0, 0.0, 25.0, 70.0):
        basis = ned_basis(np.radians(latitude_deg), np.radians(45.0))
        assert basis[2, EAST_INDEX] == pytest.approx(0.0, abs=1.0e-15)


def test_frame_origin_maps_to_zero():
    frame = NedFrame(np.radians(51.5), np.radians(-0.12), 10_000.0)
    assert frame.ecef_to_ned_m(frame.origin_ecef_m)[0] == pytest.approx([0.0, 0.0, 0.0], abs=1.0e-6)


def test_altitude_above_the_origin_is_negative_down():
    """The trap NED sets for anyone used to ENU: up is negative z."""
    latitude_rad, longitude_rad = np.radians(51.5), np.radians(-0.12)
    frame = NedFrame(latitude_rad, longitude_rad, 10_000.0)
    higher_m = geodetic_to_ecef_m(latitude_rad, longitude_rad, 11_000.0)
    assert frame.ecef_to_ned_m(higher_m)[0] == pytest.approx([0.0, 0.0, -1000.0], abs=1.0e-6)


def test_north_of_the_origin_is_positive_north():
    frame = NedFrame(0.0, 0.0, 0.0)
    northward_m = geodetic_to_ecef_m(np.radians(1.0), 0.0)
    local = frame.ecef_to_ned_m(northward_m)[0]
    assert local[NORTH_INDEX] > 0.0
    assert abs(local[EAST_INDEX]) < 1.0e-6


def test_ned_round_trip_preserves_position():
    frame = NedFrame(np.radians(-33.9), np.radians(151.2), 10_000.0)
    rng = np.random.default_rng(1)
    points_ned_m = rng.uniform(-500_000.0, 500_000.0, size=(50, 3))
    recovered_m = frame.ecef_to_ned_m(frame.ned_to_ecef_m(points_ned_m))
    assert recovered_m == pytest.approx(points_ned_m, abs=1.0e-6)


def test_rebasing_rotates_as_well_as_translates():
    """A point fixed in ECEF gets different local coordinates from a different
    origin, and not merely offset ones - the trap rebasing has to respect."""
    first = NedFrame(0.0, 0.0, 0.0)
    second = first.rebase(np.radians(60.0), np.radians(90.0))
    point_ecef_m = geodetic_to_ecef_m(np.radians(10.0), np.radians(10.0), 10_000.0)

    in_first = first.ecef_to_ned_m(point_ecef_m)[0]
    in_second = second.ecef_to_ned_m(point_ecef_m)[0]
    # What a translation-only rebase would predict, and it is wrong by hundreds
    # of kilometres because the basis rotated with the origin.
    new_origin_in_first = first.ecef_to_ned_m(second.origin_ecef_m)[0]
    assert np.linalg.norm(in_second - (in_first - new_origin_in_first)) > 100_000.0
    # Both frames still describe the same physical point.
    assert second.ned_to_ecef_m(in_second)[0] == pytest.approx(point_ecef_m[0], abs=1.0e-6)


# -- attitude -----------------------------------------------------------------

def test_level_flight_is_the_identity_in_ned():
    """NED is the frame the aviation angles are defined in, so a level aircraft
    heading north needs no rotation at all - the reason for using it."""
    assert body_to_ned_rotation(0.0, 0.0, 0.0) == pytest.approx(np.eye(3), abs=1.0e-12)


def test_heading_turns_the_nose_towards_east():
    east_bound = body_to_ned_rotation(np.radians(90.0), 0.0, 0.0)
    assert east_bound[:, NOSE] == pytest.approx([0.0, 1.0, 0.0], abs=1.0e-12)
    assert east_bound[:, RIGHT_WING] == pytest.approx([-1.0, 0.0, 0.0], abs=1.0e-12)


def test_pitch_lifts_the_nose_and_roll_drops_the_right_wing():
    climbing = body_to_ned_rotation(0.0, np.radians(10.0), 0.0)
    # Nose up is negative down.
    assert climbing[DOWN_INDEX, NOSE] == pytest.approx(-np.sin(np.radians(10.0)), abs=1.0e-12)

    banked = body_to_ned_rotation(0.0, 0.0, np.radians(30.0))
    assert banked[DOWN_INDEX, RIGHT_WING] == pytest.approx(np.sin(np.radians(30.0)), abs=1.0e-12)


def test_body_rotation_stays_orthonormal():
    rotation = body_to_ned_rotation(np.radians(200.0), np.radians(-5.0), np.radians(25.0))
    assert rotation.T @ rotation == pytest.approx(np.eye(3), abs=1.0e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1.0e-12)


# -- placement ----------------------------------------------------------------

def test_placement_at_the_frame_origin_is_almost_the_identity():
    frame = NedFrame(np.radians(51.5), np.radians(-0.12), 0.0)
    matrix = placement_matrix(frame, np.radians(51.5), np.radians(-0.12), 0.0)
    assert matrix == pytest.approx(np.eye(4), abs=1.0e-9)


def test_placement_puts_an_aircraft_where_it_belongs():
    frame = NedFrame(np.radians(51.5), np.radians(-0.12), 0.0)
    matrix = placement_matrix(frame, np.radians(51.6), np.radians(-0.12), 10_000.0)

    # A tenth of a degree north, ten km up: north positive, down negative.
    assert matrix[NORTH_INDEX, 3] == pytest.approx(11_100.0, rel=0.01)
    assert matrix[EAST_INDEX, 3] == pytest.approx(0.0, abs=1.0)
    assert matrix[DOWN_INDEX, 3] == pytest.approx(-10_000.0, rel=1.0e-3)


def test_placement_rotation_stays_a_rotation():
    frame = NedFrame(np.radians(51.5), np.radians(-0.12), 0.0)
    matrix = placement_matrix(
        frame, np.radians(40.0), np.radians(-70.0), 11_000.0,
        heading_rad=np.radians(250.0), pitch_rad=np.radians(3.0), roll_rad=np.radians(-15.0),
    )
    rotation = matrix[:3, :3]
    assert rotation.T @ rotation == pytest.approx(np.eye(3), abs=1.0e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1.0e-12)


def test_a_distant_aircraft_is_tilted_by_the_earths_curvature():
    """Attitude uses the NED basis at the AIRCRAFT, not at the frame origin. An
    aircraft 500 km away is level in its own frame and visibly tilted in ours -
    getting this wrong is what makes distant traffic lean over."""
    frame = NedFrame(0.0, 0.0, 0.0)
    near = placement_matrix(frame, np.radians(0.1), 0.0, 10_000.0)
    far = placement_matrix(frame, np.radians(4.5), 0.0, 10_000.0)

    assert near[:3, :3] == pytest.approx(np.eye(3), abs=2.0e-3)
    tilt_deg = np.degrees(np.arccos(np.clip(far[DOWN_INDEX, BELLY], -1.0, 1.0)))
    assert tilt_deg == pytest.approx(4.5, abs=0.1)
