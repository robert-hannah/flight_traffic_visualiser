from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from globe_vis.geodesy.frames import NedFrame
from globe_vis.geodesy.horizon import horizon_distance_radii
from globe_vis.geodesy.wgs84 import radii_to_metres

# Near plane as a fraction of altitude, far plane as a multiple of horizon
# distance. Keeping both proportional pins the near/far ratio at every zoom.
NEAR_PLANE_ALTITUDE_FRACTION = 0.02
FAR_PLANE_HORIZON_MULTIPLE = 1.6
# Keeps the far plane off zero when the camera is on the surface and the horizon
# distance collapses.
FAR_PLANE_MARGIN_RADII = 0.05
MIN_NEAR_PLANE_RADII = 1.0e-7

# Local-layer clip planes for an orbiting camera, as fractions of the distance to
# what it orbits. Ratio is pinned at 2e4 at any zoom, comfortably inside what a
# 24-bit depth buffer resolves.
ORBIT_NEAR_RANGE_FRACTION = 1.0e-3
ORBIT_FAR_RANGE_MULTIPLE = 20.0

# Pilot view: the nearest geometry is a wingtip at a couple of metres, and the
# far plane only has to cover nearby traffic - the horizon belongs to layer 0.
# Ratio 5e4. Modelling a cockpit interior would drop near to ~0.5 m and push the
# ratio to 1e5, which is where co-planar surfaces start to z-fight.
PILOT_NEAR_PLANE_M = 1.0
PILOT_FAR_PLANE_M = 50_000.0


@dataclass(frozen=True)
class CameraPose:
    """One logical camera pose, in ECEF scene units.

    Every camera mode produces one of these; splitting it across the two render
    layers is then the same code regardless of which mode made it.
    """

    position_radii: NDArray[np.float64]
    focal_point_radii: NDArray[np.float64]
    up: NDArray[np.float64]
    vertical_fov_deg: float


@dataclass(frozen=True)
class ViewGeometry:
    """What the scene needs to know about the camera in order to draw itself.

    Passed as one object rather than a handful of floats because every element
    wants a different subset - the graticule needs the horizon, the traffic
    symbols need the pixel scale - and a positional float list is how a caller
    ends up silently passing the wrong one.
    """

    camera_position_radii: NDArray[np.float64]
    #: From the earth's centre towards the camera - NOT the way it is looking.
    camera_direction_unit: NDArray[np.float64]
    #: The way the camera is actually looking, which in the oblique and pilot
    #: views has nothing to do with the direction above.
    view_direction_unit: NDArray[np.float64]
    distance_from_centre_radii: float
    surface_radius_radii: float
    # World size of one pixel at one scene unit of range. Multiply by an object's
    # range to get the size a pixel covers there, which is what keeps map
    # symbology a constant size on screen at any zoom.
    radii_per_pixel_at_unit_range: float

    @classmethod
    def from_pose(
        cls,
        pose: CameraPose,
        distance_from_centre_radii: float,
        surface_radius_radii: float,
        viewport_height_px: int,
    ) -> ViewGeometry:
        """Derive the view geometry from a pose and the viewport it fills."""
        half_fov_rad = np.radians(pose.vertical_fov_deg) * 0.5
        radii_per_pixel = 2.0 * np.tan(half_fov_rad) / max(viewport_height_px, 1)
        direction_unit = pose.position_radii / np.linalg.norm(pose.position_radii)
        view_direction = pose.focal_point_radii - pose.position_radii
        return cls(
            camera_position_radii=pose.position_radii,
            camera_direction_unit=direction_unit,
            view_direction_unit=view_direction / np.linalg.norm(view_direction),
            distance_from_centre_radii=distance_from_centre_radii,
            surface_radius_radii=surface_radius_radii,
            radii_per_pixel_at_unit_range=float(radii_per_pixel),
        )


@dataclass(frozen=True)
class LayerCamera:
    """Camera parameters for one layer, in that layer's own units and frame."""

    position: NDArray[np.float64]
    focal_point: NDArray[np.float64]
    up: NDArray[np.float64]
    vertical_fov_deg: float
    near: float
    far: float


def globe_layer_camera(
    pose: CameraPose, altitude_radii: float, surface_radius_radii: float = 1.0
) -> LayerCamera:
    """Layer 0 parameters: scene units, clip planes driven by altitude.

    Straight through, because layer 0's world frame is the frame the pose is
    already expressed in.
    """
    distance_from_centre_radii = float(np.linalg.norm(pose.position_radii))
    near = max(altitude_radii * NEAR_PLANE_ALTITUDE_FRACTION, MIN_NEAR_PLANE_RADII)
    far = (horizon_distance_radii(distance_from_centre_radii, surface_radius_radii)
           * FAR_PLANE_HORIZON_MULTIPLE + FAR_PLANE_MARGIN_RADII)
    return LayerCamera(
        position=pose.position_radii,
        focal_point=pose.focal_point_radii,
        up=pose.up,
        vertical_fov_deg=pose.vertical_fov_deg,
        near=near,
        far=far,
    )


def local_layer_camera(
    pose: CameraPose, frame: NedFrame, near_m: float, far_m: float
) -> LayerCamera:
    """Layer 1 parameters: the same pose, expressed in NED metres.

    WHY NOT SHARE ONE vtkCamera BETWEEN THE LAYERS
        Two reasons, either sufficient. The layers have different world frames -
        scene units about the earth's centre versus metres about a local origin -
        so the same pose is a completely different position vector in each. And a
        vtkCamera carries one clipping range, while the entire point of the split
        is that the two layers need different ones.

    The projections still agree, because the position, orientation and view angle
    describe the same physical camera. Only the coordinates it is written in
    differ, so the two images composite.
    """
    position_m = frame.ecef_to_ned_m(radii_to_metres(pose.position_radii))[0]
    focal_point_m = frame.ecef_to_ned_m(radii_to_metres(pose.focal_point_radii))[0]
    # Up is a direction, so it rotates into the frame without the translation.
    up_ned = frame.basis.T @ pose.up
    return LayerCamera(
        position=position_m,
        focal_point=focal_point_m,
        up=up_ned,
        vertical_fov_deg=pose.vertical_fov_deg,
        near=near_m,
        far=far_m,
    )


def orbit_clip_range_m(range_m: float) -> tuple[float, float]:
    """Local-layer clip range for a camera orbiting something `range_m` away.

    Same adaptive-clipping idea as the globe layer's altitude-driven range, with
    a different driving parameter.
    """
    return range_m * ORBIT_NEAR_RANGE_FRACTION, range_m * ORBIT_FAR_RANGE_MULTIPLE


def pilot_clip_range_m() -> tuple[float, float]:
    """Local-layer clip range from the cockpit. Fixed; nothing about it scales."""
    return PILOT_NEAR_PLANE_M, PILOT_FAR_PLANE_M
