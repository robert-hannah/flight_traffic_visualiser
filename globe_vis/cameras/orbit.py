from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from globe_vis.cameras.derive import CameraPose
from globe_vis.geodesy.wgs84 import metres_to_radii

# Stops the oblique camera reaching the poles of its own orbit, where azimuth
# stops meaning anything and the up-vector derivation degenerates.
MIN_ELEVATION_DEG = -80.0
MAX_ELEVATION_DEG = 80.0

# 30 m is inside the wingspan of a narrowbody; 500 km is where the local layer
# stops being the right place to draw anything anyway.
MIN_RANGE_M = 30.0
MAX_RANGE_M = 500_000.0

# Same geometric step as the globe's wheel, so zoom feels the same in both.
ZOOM_STEP_PER_NOTCH = 1.18


def orbit_pose(
    centre_radii: NDArray[np.float64],
    forward_axis: NDArray[np.float64],
    right_axis: NDArray[np.float64],
    up_axis: NDArray[np.float64],
    azimuth_deg: float,
    elevation_deg: float,
    range_radii: float,
    vertical_fov_deg: float,
) -> CameraPose:
    """A camera orbiting a point, looking at it. Scene units throughout.

    Azimuth is measured from `forward_axis` towards `right_axis`, elevation up
    from the plane they span. All three axes are passed explicitly rather than
    derived from two, because the two frames that use this disagree about
    handedness - (x, y, z) at the earth's centre against (north, east, up) at an
    aircraft - and inferring the third axis would silently mirror one of them.

    THE GLOBAL VIEW IS THIS FUNCTION TOO
        Centre the earth, pass (x, y, z), and azimuth becomes longitude,
        elevation becomes latitude and up becomes the spin axis. That is not a
        coincidence to be tidied away later - it is why there is one orbit
        implementation rather than two.
    """
    azimuth_rad, elevation_rad = np.radians(azimuth_deg), np.radians(elevation_deg)
    direction_unit = (
        np.cos(elevation_rad) * (np.cos(azimuth_rad) * forward_axis
                                 + np.sin(azimuth_rad) * right_axis)
        + np.sin(elevation_rad) * up_axis
    )

    # Up rederived from the frame's own up axis every time, never integrated, so
    # roll cannot accumulate however the camera is dragged around.
    up_vector = up_axis - direction_unit * np.dot(up_axis, direction_unit)
    up_norm = np.linalg.norm(up_vector)
    if up_norm < 1.0e-9:
        # Looking straight up or down the frame's own axis: any perpendicular
        # will do, and the elevation clamps exist so this stays unreachable.
        up_vector, up_norm = forward_axis, 1.0

    return CameraPose(
        position_radii=centre_radii + range_radii * direction_unit,
        focal_point_radii=centre_radii,
        up=up_vector / up_norm,
        vertical_fov_deg=vertical_fov_deg,
    )


@dataclass
class ObliqueCameraState:
    """Oblique view pose: where the camera sits relative to the focus aircraft.

    Azimuth is a bearing from the aircraft, so 0 puts the camera due north of it
    looking south; elevation is degrees above the aircraft's local horizontal.
    """

    azimuth_deg: float = 150.0
    elevation_deg: float = 12.0
    range_m: float = 400.0
    vertical_fov_deg: float = 30.0

    @property
    def range_radii(self) -> float:
        """Orbit range in scene units, for the globe layer's camera."""
        return float(metres_to_radii(self.range_m))

    def zoom_by_notches(self, notches: float) -> None:
        """Change range geometrically; positive notches move closer."""
        self.range_m *= ZOOM_STEP_PER_NOTCH ** (-notches)
        self.clamp()

    def clamp(self) -> None:
        """Apply the pose constraints in place."""
        self.azimuth_deg = (self.azimuth_deg + 180.0) % 360.0 - 180.0
        self.elevation_deg = float(
            np.clip(self.elevation_deg, MIN_ELEVATION_DEG, MAX_ELEVATION_DEG)
        )
        self.range_m = float(np.clip(self.range_m, MIN_RANGE_M, MAX_RANGE_M))
