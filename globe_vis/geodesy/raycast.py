from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from globe_vis.geodesy.wgs84 import (
    WGS84_SEMI_MAJOR_AXIS_M,
    WGS84_SEMI_MINOR_AXIS_M,
    ecef_to_geodetic_m,
)

# Squashing z by this maps the ellipsoid onto a unit sphere, where the
# intersection is a plain quadratic. The ray parameter is unaffected by the
# squash, so the root found there is the root in the real frame.
POLAR_SQUASH = WGS84_SEMI_MAJOR_AXIS_M / WGS84_SEMI_MINOR_AXIS_M


def ray_ellipsoid_intersection_radii(
    origin_radii: NDArray[np.float64], direction_unit: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Nearest hit of a ray on the WGS84 ellipsoid, in scene units, shape (3,).

    Returns None when the ray misses - looking past the limb at space, which the
    global view cannot do but the pilot view will. Both inputs are scene units;
    `direction_unit` must be normalised.
    """
    squash = np.array([1.0, 1.0, POLAR_SQUASH])
    squashed_origin = origin_radii * squash
    squashed_direction = direction_unit * squash

    quadratic_a = squashed_direction @ squashed_direction
    quadratic_b = 2.0 * (squashed_origin @ squashed_direction)
    quadratic_c = squashed_origin @ squashed_origin - 1.0

    discriminant = quadratic_b**2 - 4.0 * quadratic_a * quadratic_c
    if discriminant < 0.0:
        return None

    root_offset = np.sqrt(discriminant)
    near_distance = (-quadratic_b - root_offset) / (2.0 * quadratic_a)
    far_distance = (-quadratic_b + root_offset) / (2.0 * quadratic_a)
    # The near root is behind the camera when it is inside the ellipsoid.
    hit_distance = near_distance if near_distance > 0.0 else far_distance
    if hit_distance <= 0.0:
        return None
    return origin_radii + hit_distance * direction_unit


def view_ray_geodetic(
    origin_radii: NDArray[np.float64], direction_unit: NDArray[np.float64]
) -> tuple[float, float] | None:
    """Geodetic (latitude_rad, longitude_rad) where a view ray meets the ground.

    Geodetic, not geocentric: the two differ by up to 11 arcminutes, which is
    about 21 km on the ground at mid latitudes - far too much for a position
    readout, and the reason this does not just report the camera's own latitude.
    """
    hit_radii = ray_ellipsoid_intersection_radii(origin_radii, direction_unit)
    if hit_radii is None:
        return None
    latitude_rad, longitude_rad, _ = ecef_to_geodetic_m(hit_radii * WGS84_SEMI_MAJOR_AXIS_M)
    return float(latitude_rad[0]), float(longitude_rad[0])
