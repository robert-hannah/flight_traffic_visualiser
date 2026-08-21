from __future__ import annotations

import numpy as np
import pytest

from globe_vis.geodesy.raycast import ray_ellipsoid_intersection_radii, view_ray_geodetic
from globe_vis.geodesy.wgs84 import (
    WGS84_SEMI_MAJOR_AXIS_M,
    WGS84_SEMI_MINOR_AXIS_M,
    geodetic_to_ecef_radii,
)

POLAR_RADIUS_RADII = WGS84_SEMI_MINOR_AXIS_M / WGS84_SEMI_MAJOR_AXIS_M


def test_looking_straight_down_at_the_equator():
    hit = ray_ellipsoid_intersection_radii(np.array([4.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
    assert hit == pytest.approx([1.0, 0.0, 0.0], abs=1.0e-12)


def test_looking_straight_down_at_the_pole_hits_the_semi_minor_axis():
    """A sphere would put this at 1.0; the flattening is the point."""
    hit = ray_ellipsoid_intersection_radii(np.array([0.0, 0.0, 4.0]), np.array([0.0, 0.0, -1.0]))
    assert hit == pytest.approx([0.0, 0.0, POLAR_RADIUS_RADII], abs=1.0e-12)


def test_the_near_surface_is_returned_not_the_far_one():
    hit = ray_ellipsoid_intersection_radii(np.array([4.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
    assert hit[0] > 0.0


def test_a_ray_past_the_limb_misses():
    # From four radii out the earth subtends about 14.5 degrees; look well clear.
    direction = np.array([-np.cos(np.radians(40.0)), np.sin(np.radians(40.0)), 0.0])
    assert ray_ellipsoid_intersection_radii(np.array([4.0, 0.0, 0.0]), direction) is None


def test_a_ray_pointing_away_from_the_earth_misses():
    assert ray_ellipsoid_intersection_radii(np.array([4.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])) is None


def test_a_grazing_ray_hits_near_the_limb():
    """Just inside the tangent ray the surface must still be found.

    The limb sits at asin(1/d) from the nadir direction as seen from the camera,
    which is not the same as the central angle acos(1/d) subtended at the earth.
    """
    tangent_angle_rad = np.arcsin(1.0 / 4.0)
    direction = np.array([-np.cos(tangent_angle_rad * 0.99), np.sin(tangent_angle_rad * 0.99), 0.0])
    hit = ray_ellipsoid_intersection_radii(np.array([4.0, 0.0, 0.0]), direction)
    assert hit is not None
    # In the equatorial plane every surface point is exactly one radius out.
    assert np.linalg.norm(hit) == pytest.approx(1.0, abs=1.0e-9)


def test_a_ray_just_outside_the_tangent_angle_misses():
    tangent_angle_rad = np.arcsin(1.0 / 4.0)
    direction = np.array([-np.cos(tangent_angle_rad * 1.01), np.sin(tangent_angle_rad * 1.01), 0.0])
    assert ray_ellipsoid_intersection_radii(np.array([4.0, 0.0, 0.0]), direction) is None


def test_view_ray_geodetic_recovers_the_point_looked_at():
    latitude_rad, longitude_rad = np.radians(45.0), np.radians(-30.0)
    surface_radii = geodetic_to_ecef_radii(latitude_rad, longitude_rad)[0]
    # Stand off along the local vertical and look back down it.
    up_unit = surface_radii / np.linalg.norm(surface_radii)
    origin_radii = surface_radii + 3.0 * up_unit

    ground = view_ray_geodetic(origin_radii, -up_unit)
    assert ground is not None
    assert np.degrees(ground[0]) == pytest.approx(45.0, abs=0.2)
    assert np.degrees(ground[1]) == pytest.approx(-30.0, abs=1.0e-9)


def test_geodetic_readout_differs_from_the_cameras_own_latitude():
    """Why the readout raycasts instead of printing the camera's latitude: the
    camera's is geocentric, and at mid latitudes the two are ~11 arcmin apart."""
    geocentric_latitude_deg = 45.0
    latitude_rad = np.radians(geocentric_latitude_deg)
    direction_unit = np.array([np.cos(latitude_rad), 0.0, np.sin(latitude_rad)])

    ground = view_ray_geodetic(4.0 * direction_unit, -direction_unit)
    assert ground is not None
    difference_deg = abs(np.degrees(ground[0]) - geocentric_latitude_deg)
    assert difference_deg == pytest.approx(0.19, abs=0.01)


def test_view_ray_geodetic_returns_none_on_a_miss():
    assert view_ray_geodetic(np.array([4.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])) is None
