from __future__ import annotations

import numpy as np

# Horizon geometry treats the earth as a sphere of whatever radius the caller
# passes - which is the local surface radius under the camera, not a fixed 1.0.
# Flattening then matters here only through that radius, and the residual error
# from the surface curving away is well under a pixel at any camera altitude.


def horizon_cosine(distance_from_centre_radii: float, surface_radius_radii: float = 1.0) -> float:
    """Cosine of the central angle from the sub-camera point to the horizon.

    A surface point with unit direction p is beyond the horizon exactly when
    dot(p, camera_direction) falls below this value.
    """
    return surface_radius_radii / distance_from_centre_radii


def visible_cap_cosine_span(
    distance_from_centre_radii: float, surface_radius_radii: float = 1.0
) -> float:
    """Range of cosines spanned by the visible cap: 1 at nadir down to the horizon.

    Collapses towards zero as the camera descends - 1.6e-3 at 10 km - which is
    why anything fading towards the limb must scale with this rather than use a
    fixed cosine width.
    """
    return 1.0 - horizon_cosine(distance_from_centre_radii, surface_radius_radii)


def horizon_central_angle_rad(
    distance_from_centre_radii: float, surface_radius_radii: float = 1.0
) -> float:
    """Angular radius of the visible cap, measured at the earth's centre."""
    return float(np.arccos(np.clip(
        horizon_cosine(distance_from_centre_radii, surface_radius_radii), -1.0, 1.0
    )))


def horizon_distance_radii(
    distance_from_centre_radii: float, surface_radius_radii: float = 1.0
) -> float:
    """Straight-line distance from the camera to the horizon, in scene units."""
    return float(np.sqrt(max(distance_from_centre_radii**2 - surface_radius_radii**2, 0.0)))


def mutual_visibility_cosine(
    distance_a_radii: float,
    distance_b_radii: float | np.ndarray,
    surface_radius_radii: float = 1.0,
) -> float | np.ndarray:
    """Cosine of the largest central angle at which two points can still see
    each other over the earth's bulge.

    Each point sees to its own horizon, so the reachable angle is the sum of the
    two horizon angles. This is why an aircraft at 10 km stays visible slightly
    beyond the point where the ground beneath it has already gone over the limb -
    culling traffic against the surface horizon would clip it too early.
    """
    horizon_angle_a_rad = horizon_central_angle_rad(distance_a_radii, surface_radius_radii)
    horizon_angle_b_rad = np.arccos(np.clip(
        surface_radius_radii / np.asarray(distance_b_radii, dtype=float), -1.0, 1.0
    ))
    return np.cos(horizon_angle_a_rad + horizon_angle_b_rad)


def half_visible_arc_rad(
    distance_from_centre_radii: float,
    vertical_fov_deg: float,
    surface_radius_radii: float = 1.0,
) -> float:
    """Half the central angle of surface covered by the viewport height.

    Sine rule on the triangle (centre, camera, surface hit of the edge ray):
    theta = asin(d sin alpha / r) - alpha, capped at the horizon angle for when
    the edge ray misses the earth entirely. Dividing by half the viewport height
    gives degrees of arc per pixel of drag, which is what keeps the ground
    tracking the cursor at every zoom level.
    """
    horizon_angle_rad = horizon_central_angle_rad(distance_from_centre_radii, surface_radius_radii)
    half_fov_rad = np.radians(vertical_fov_deg) * 0.5
    edge_ray_offset = distance_from_centre_radii * np.sin(half_fov_rad) / surface_radius_radii
    if edge_ray_offset >= 1.0:
        return horizon_angle_rad
    return float(min(np.arcsin(edge_ray_offset) - half_fov_rad, horizon_angle_rad))
