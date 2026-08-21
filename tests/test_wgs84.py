from __future__ import annotations

import numpy as np
import pytest

from globe_vis.geodesy.wgs84 import (
    WGS84_SEMI_MAJOR_AXIS_M,
    WGS84_SEMI_MINOR_AXIS_M,
    ecef_to_geodetic_m,
    geocentric_surface_radius_radii,
    geocentric_to_geodetic_latitude_rad,
    geodetic_to_ecef_m,
    geodetic_to_geocentric_latitude_rad,
    geodetic_to_ecef_radii,
    metres_to_radii,
    radii_to_metres,
)


def test_equator_prime_meridian_sits_on_the_x_axis():
    point_m = geodetic_to_ecef_m(0.0, 0.0)[0]
    assert point_m == pytest.approx([WGS84_SEMI_MAJOR_AXIS_M, 0.0, 0.0], abs=1.0e-6)


def test_equator_at_ninety_east_sits_on_the_y_axis():
    point_m = geodetic_to_ecef_m(0.0, np.pi / 2)[0]
    assert point_m == pytest.approx([0.0, WGS84_SEMI_MAJOR_AXIS_M, 0.0], abs=1.0e-6)


def test_pole_sits_at_the_semi_minor_axis():
    """The flattening is the whole reason for using an ellipsoid, so pin it down."""
    point_m = geodetic_to_ecef_m(np.pi / 2, 0.0)[0]
    assert point_m[2] == pytest.approx(WGS84_SEMI_MINOR_AXIS_M, abs=1.0e-6)
    assert np.hypot(point_m[0], point_m[1]) == pytest.approx(0.0, abs=1.0e-6)


def test_height_is_measured_along_the_ellipsoid_normal():
    surface_m = geodetic_to_ecef_m(np.radians(45.0), np.radians(30.0))[0]
    raised_m = geodetic_to_ecef_m(np.radians(45.0), np.radians(30.0), 1000.0)[0]
    assert np.linalg.norm(raised_m - surface_m) == pytest.approx(1000.0, abs=1.0e-6)
    # Away from the equator and poles the normal does not pass through the centre,
    # so the raised point is NOT just the surface point scaled up.
    scaled_surface_m = surface_m * (np.linalg.norm(raised_m) / np.linalg.norm(surface_m))
    assert np.linalg.norm(raised_m - scaled_surface_m) > 1.0


def test_geodetic_round_trip_is_sub_millimetre():
    rng = np.random.default_rng(0)
    latitudes_rad = rng.uniform(-np.pi / 2 * 0.999, np.pi / 2 * 0.999, 200)
    longitudes_rad = rng.uniform(-np.pi, np.pi, 200)
    heights_m = rng.uniform(-500.0, 40_000.0, 200)

    points_m = geodetic_to_ecef_m(latitudes_rad, longitudes_rad, heights_m)
    recovered_lat_rad, recovered_lon_rad, recovered_height_m = ecef_to_geodetic_m(points_m)

    assert recovered_lat_rad == pytest.approx(latitudes_rad, abs=1.0e-11)
    assert recovered_lon_rad == pytest.approx(longitudes_rad, abs=1.0e-11)
    assert recovered_height_m == pytest.approx(heights_m, abs=1.0e-4)


def test_round_trip_holds_at_the_pole():
    """The horizontal height formula divides by cos(latitude), so check the branch."""
    point_m = geodetic_to_ecef_m(np.pi / 2, 0.0, 10_000.0)
    latitude_rad, _, height_m = ecef_to_geodetic_m(point_m)
    assert float(latitude_rad[0]) == pytest.approx(np.pi / 2, abs=1.0e-9)
    assert float(height_m[0]) == pytest.approx(10_000.0, abs=1.0e-3)


def test_geocentric_latitude_lags_geodetic_by_up_to_eleven_arcminutes():
    """The largest gap is at 45 degrees, and it is 21 km on the ground - which is
    why every latitude crossing between chart and direction goes through this."""
    difference_deg = 45.0 - np.degrees(geodetic_to_geocentric_latitude_rad(np.radians(45.0)))
    assert difference_deg == pytest.approx(0.19, abs=0.01)


def test_latitude_conversions_agree_at_the_equator_and_poles():
    for latitude_deg in (-90.0, 0.0, 90.0):
        latitude_rad = np.radians(latitude_deg)
        converted = geodetic_to_geocentric_latitude_rad(latitude_rad)
        assert float(converted) == pytest.approx(latitude_rad, abs=1.0e-12)


def test_latitude_conversions_round_trip():
    latitudes_rad = np.radians(np.linspace(-89.0, 89.0, 50))
    recovered = geocentric_to_geodetic_latitude_rad(
        geodetic_to_geocentric_latitude_rad(latitudes_rad)
    )
    assert recovered == pytest.approx(latitudes_rad, abs=1.0e-12)


def test_geocentric_latitude_matches_the_direction_to_the_surface_point():
    """The definition made concrete: the ECEF direction of a geodetic point makes
    the geocentric angle with the equatorial plane."""
    latitude_rad = np.radians(52.0)
    point_radii = geodetic_to_ecef_radii(latitude_rad, 0.0)[0]
    direction_angle_rad = np.arctan2(point_radii[2], np.hypot(point_radii[0], point_radii[1]))
    assert direction_angle_rad == pytest.approx(
        float(geodetic_to_geocentric_latitude_rad(latitude_rad)), abs=1.0e-12
    )


def test_surface_radius_spans_equator_to_pole():
    polar_radius_radii = WGS84_SEMI_MINOR_AXIS_M / WGS84_SEMI_MAJOR_AXIS_M
    assert float(geocentric_surface_radius_radii(0.0)) == pytest.approx(1.0)
    assert float(geocentric_surface_radius_radii(np.pi / 2)) == pytest.approx(polar_radius_radii)
    # 21 km of difference, which is why camera altitude is measured from it.
    assert (1.0 - polar_radius_radii) * WGS84_SEMI_MAJOR_AXIS_M == pytest.approx(21_385.0, abs=10.0)


def test_surface_radius_matches_the_actual_surface_point():
    """The check that ties the closed form to the ellipsoid itself."""
    geodetic_latitude_rad = np.radians(51.5)
    surface_radii = geodetic_to_ecef_radii(geodetic_latitude_rad, np.radians(-0.12))[0]
    geocentric_latitude_rad = geodetic_to_geocentric_latitude_rad(geodetic_latitude_rad)
    assert float(geocentric_surface_radius_radii(geocentric_latitude_rad)) == pytest.approx(
        float(np.linalg.norm(surface_radii)), abs=1.0e-12
    )


def test_scene_units_put_the_equator_at_one():
    point_radii = geodetic_to_ecef_radii(0.0, np.radians(123.0))[0]
    assert np.linalg.norm(point_radii) == pytest.approx(1.0, abs=1.0e-12)


def test_unit_conversion_round_trips():
    assert radii_to_metres(metres_to_radii(10_000.0)) == pytest.approx(10_000.0)
    assert metres_to_radii(WGS84_SEMI_MAJOR_AXIS_M) == pytest.approx(1.0)
