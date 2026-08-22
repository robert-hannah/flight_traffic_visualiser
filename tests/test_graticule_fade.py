from __future__ import annotations

import numpy as np
import pytest

from globe_vis.geodesy.wgs84 import (
    WGS84_SEMI_MAJOR_AXIS_M,
    WGS84_SEMI_MINOR_AXIS_M,
    metres_to_radii,
)
from globe_vis.scene.graticule import (
    LIMB_FADE_FRACTION,
    MINOR_GRATICULE_DIVISIONS,
    build_graticule,
    limb_fade_alpha,
)

CRUISE_DISTANCE_RADII = 1.0 + metres_to_radii(10_000.0)
GLOBAL_VIEW_DISTANCE_RADII = 4.0

CAMERA_DIRECTION_UNIT = np.array([1.0, 0.0, 0.0])


def directions_at_angles_from_camera(angles_deg) -> np.ndarray:
    """Unit surface directions offset from the sub-camera point, shape (N, 3)."""
    angles_rad = np.radians(np.atleast_1d(angles_deg))
    return np.column_stack([np.cos(angles_rad), np.sin(angles_rad), np.zeros_like(angles_rad)])


@pytest.mark.parametrize("distance_radii", [CRUISE_DISTANCE_RADII, GLOBAL_VIEW_DISTANCE_RADII])
def test_directly_below_the_camera_is_fully_opaque(distance_radii):
    """The old fixed-width fade left this at ~4% alpha at cruise, i.e. invisible."""
    alpha = limb_fade_alpha(directions_at_angles_from_camera(0.0), CAMERA_DIRECTION_UNIT, distance_radii)
    assert alpha == pytest.approx([1.0])


@pytest.mark.parametrize("distance_radii", [CRUISE_DISTANCE_RADII, GLOBAL_VIEW_DISTANCE_RADII])
def test_beyond_the_horizon_is_fully_transparent(distance_radii):
    horizon_angle_deg = np.degrees(np.arccos(1.0 / distance_radii))
    alpha = limb_fade_alpha(
        directions_at_angles_from_camera(horizon_angle_deg * 1.05), CAMERA_DIRECTION_UNIT, distance_radii
    )
    assert alpha == pytest.approx([0.0])


@pytest.mark.parametrize("distance_radii", [CRUISE_DISTANCE_RADII, GLOBAL_VIEW_DISTANCE_RADII])
def test_alpha_decreases_monotonically_towards_the_limb(distance_radii):
    horizon_angle_deg = np.degrees(np.arccos(1.0 / distance_radii))
    angles_deg = np.linspace(0.0, horizon_angle_deg, 25)
    alpha = limb_fade_alpha(
        directions_at_angles_from_camera(angles_deg), CAMERA_DIRECTION_UNIT, distance_radii
    )
    assert np.all(np.diff(alpha) <= 1.0e-12)


@pytest.mark.parametrize("distance_radii", [CRUISE_DISTANCE_RADII, GLOBAL_VIEW_DISTANCE_RADII])
def test_the_ramp_is_half_way_up_at_half_the_fade_width(distance_radii):
    """The point of scaling with the cap: the same fraction of the cap gives the
    same alpha at 10 km as at four radii out. A fixed cosine width did not."""
    horizon_cosine = 1.0 / distance_radii
    half_fade_cosine = horizon_cosine + 0.5 * LIMB_FADE_FRACTION * (1.0 - horizon_cosine)
    angle_deg = np.degrees(np.arccos(half_fade_cosine))
    alpha = limb_fade_alpha(
        directions_at_angles_from_camera(angle_deg), CAMERA_DIRECTION_UNIT, distance_radii
    )
    assert alpha == pytest.approx([0.5], abs=1.0e-9)


def test_graticule_mesh_structure():
    graticule = build_graticule(spacing_deg=15.0, points_per_line=181)
    # 24 meridians plus 11 parallels, poles excluded.
    assert graticule.n_lines == 35
    assert graticule.n_points == 35 * 181
    assert graticule["rgba"].shape == (graticule.n_points, 4)


def test_the_minor_graticule_leaves_out_the_lines_the_major_one_draws():
    """A minor line laid over every major one reads brighter than its neighbours
    and costs points to say nothing."""
    major_spacing_deg = 15.0
    minor_spacing_deg = major_spacing_deg / MINOR_GRATICULE_DIVISIONS
    minor = build_graticule(
        spacing_deg=minor_spacing_deg, points_per_line=181, omit_spacing_deg=major_spacing_deg
    )
    # 360 meridians and 179 parallels at one degree, less the 24 and 11 the major
    # graticule already covers.
    assert minor.n_lines == (360 - 24) + (179 - 11)

    # The two meshes partition the fine graticule: nothing dropped, nothing twice.
    major = build_graticule(spacing_deg=major_spacing_deg, points_per_line=181)
    everything = build_graticule(spacing_deg=minor_spacing_deg, points_per_line=181)
    assert minor.n_lines + major.n_lines == everything.n_lines


def test_graticule_points_lie_on_the_ellipsoid():
    graticule = build_graticule(spacing_deg=30.0, points_per_line=91)
    radii = np.linalg.norm(graticule.points, axis=1)
    # Between the semi-minor and semi-major axes, in scene units.
    polar_radius = WGS84_SEMI_MINOR_AXIS_M / WGS84_SEMI_MAJOR_AXIS_M
    assert radii.min() >= polar_radius - 1.0e-9
    assert radii.max() <= 1.0 + 1.0e-9
