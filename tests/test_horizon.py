from __future__ import annotations

import numpy as np
import pytest

from globe_vis.geodesy.horizon import (
    half_visible_arc_rad,
    horizon_central_angle_rad,
    horizon_cosine,
    horizon_distance_radii,
    visible_cap_cosine_span,
)
from globe_vis.geodesy.wgs84 import WGS84_SEMI_MAJOR_AXIS_M, metres_to_radii

# The nominal cruise case the whole design is sized around.
CRUISE_DISTANCE_RADII = 1.0 + metres_to_radii(10_000.0)


def test_cruise_horizon_matches_the_planned_numbers():
    """Geometric horizon, no refraction: sqrt(2Rh) for h << R, which is 357 km at
    10 km up. (The plan's table says 356 km; this is the value that falls out.)"""
    horizon_km = horizon_distance_radii(CRUISE_DISTANCE_RADII) * WGS84_SEMI_MAJOR_AXIS_M / 1000.0
    assert horizon_km == pytest.approx(357.3, abs=0.5)
    assert np.degrees(horizon_central_angle_rad(CRUISE_DISTANCE_RADII)) == pytest.approx(3.21, abs=0.01)


def test_visible_cap_collapses_at_low_altitude():
    """This collapse is why the limb fade has to scale with the cap, not a constant."""
    assert visible_cap_cosine_span(CRUISE_DISTANCE_RADII) == pytest.approx(1.566e-3, rel=1.0e-3)
    assert visible_cap_cosine_span(4.0) == pytest.approx(0.75, abs=1.0e-12)


def test_horizon_cosine_is_the_reciprocal_of_distance():
    assert horizon_cosine(2.5) == pytest.approx(0.4)


def test_on_the_surface_there_is_no_horizon():
    assert horizon_distance_radii(1.0) == pytest.approx(0.0)
    assert horizon_central_angle_rad(1.0) == pytest.approx(0.0)


def test_visible_arc_never_exceeds_the_horizon():
    """A wide field of view sees past the limb, and the arc must cap there."""
    for distance_radii in (1.001, 1.5, 4.0, 21.0):
        for vertical_fov_deg in (10.0, 30.0, 90.0, 150.0):
            arc_rad = half_visible_arc_rad(distance_radii, vertical_fov_deg)
            assert 0.0 <= arc_rad <= horizon_central_angle_rad(distance_radii) + 1.0e-12


def test_visible_arc_grows_with_altitude():
    arcs_rad = [half_visible_arc_rad(distance, 30.0) for distance in (1.001, 1.1, 2.0, 5.0)]
    assert arcs_rad == sorted(arcs_rad)
