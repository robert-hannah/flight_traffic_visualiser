from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from globe_vis.geodesy.horizon import half_visible_arc_rad
from globe_vis.geodesy.wgs84 import (
    WGS84_SEMI_MAJOR_AXIS_M,
    geocentric_surface_radius_radii,
)

# Stops the camera crossing a pole, where longitude becomes meaningless and the
# up-vector derivation degenerates.
MAX_CAMERA_LATITUDE_DEG = 85.0

# 1e-4 radii is 638 m; 20 radii is well beyond geostationary.
MIN_ALTITUDE_RADII = 1.0e-4
MAX_ALTITUDE_RADII = 20.0

# Altitude multiplier for one full wheel notch. Fractional notches raise this to
# a fractional power, so a trackpad's fine-grained scroll stays continuous.
ZOOM_STEP_PER_NOTCH = 1.18


class CameraMode(Enum):
    """The three views.

    Lives here rather than with the controller so the command layer can import it
    without dragging in VTK.
    """

    GLOBAL = "GLOBAL"
    OBLIQUE = "OBLIQUE"
    PILOT = "PILOT"

    @property
    def needs_focus(self) -> bool:
        """Whether the mode is meaningless without an aircraft to attach to."""
        return self is not CameraMode.GLOBAL


@dataclass
class GlobeCameraState:
    """Global-view camera pose, in the terms the user manipulates.

    Parameterised as (latitude, longitude, altitude) rather than a position
    vector: constraints become one-liners, and roll cannot accumulate because up
    is rederived from the spin axis every frame instead of integrated from mouse
    deltas.

    `latitude_deg` is GEOCENTRIC - the angle subtended at the earth's centre, not
    the geodetic latitude on a chart. It has to be, because it defines a
    direction from the centre. Anything user-facing converts.
    """

    latitude_deg: float = 25.0
    longitude_deg: float = 0.0
    altitude_radii: float = 3.0
    vertical_fov_deg: float = 30.0

    @property
    def surface_radius_radii(self) -> float:
        """Distance to the ellipsoid surface below the camera, in scene units."""
        return float(geocentric_surface_radius_radii(np.radians(self.latitude_deg)))

    @property
    def distance_from_centre_radii(self) -> float:
        """Camera distance from the earth's centre in scene units.

        Altitude is measured from the surface BELOW the camera, not from a fixed
        radius of 1.0: the ellipsoid's poles sit 21 km inside its equator, so a
        fixed radius would make 12 km over London mean 34 km over London.
        """
        return self.surface_radius_radii + self.altitude_radii

    @property
    def altitude_km(self) -> float:
        """Camera altitude above the surface in kilometres, for readouts."""
        return self.altitude_radii * WGS84_SEMI_MAJOR_AXIS_M / 1000.0

    def half_visible_arc_rad(self) -> float:
        """Half the central angle of surface spanned by the viewport height."""
        return half_visible_arc_rad(
            self.distance_from_centre_radii, self.vertical_fov_deg, self.surface_radius_radii
        )

    def direction_unit(self) -> NDArray[np.float64]:
        """Unit vector from the earth's centre towards the camera, shape (3,).

        Geocentric rather than geodetic: this is a viewing direction, and the
        0.34% flattening is far below a pixel at any global-view altitude.
        """
        latitude_rad = np.radians(self.latitude_deg)
        longitude_rad = np.radians(self.longitude_deg)
        return np.array([
            np.cos(latitude_rad) * np.cos(longitude_rad),
            np.cos(latitude_rad) * np.sin(longitude_rad),
            np.sin(latitude_rad),
        ])

    def zoom_by_notches(self, notches: float) -> None:
        """Change altitude by `notches` wheel notches; positive zooms in.

        Altitude scales geometrically, not distance from the centre, so each
        notch changes height by a fixed percentage and the wheel feels the same
        at 100,000 km as at 2 km. Fractional notches are the whole point: a
        trackpad delivers a stream of small deltas, and rounding each to a whole
        notch is what makes zoom feel stepped.
        """
        self.altitude_radii *= ZOOM_STEP_PER_NOTCH ** (-notches)
        self.clamp()

    def set_direction(self, direction_unit: NDArray[np.float64]) -> None:
        """Point the camera along a unit vector from the earth's centre.

        The inverse of `direction_unit`, so a camera pose can be handed back after
        being interpolated as a vector rather than as two angles - which is how
        it avoids the wrap at the antimeridian.
        """
        self.latitude_deg = float(np.degrees(np.arcsin(np.clip(direction_unit[2], -1.0, 1.0))))
        self.longitude_deg = float(np.degrees(np.arctan2(direction_unit[1], direction_unit[0])))

    def clamp(self) -> None:
        """Apply the pose constraints in place: wrap longitude, clamp lat and altitude."""
        self.longitude_deg = (self.longitude_deg + 180.0) % 360.0 - 180.0
        self.latitude_deg = float(
            np.clip(self.latitude_deg, -MAX_CAMERA_LATITUDE_DEG, MAX_CAMERA_LATITUDE_DEG)
        )
        self.altitude_radii = float(
            np.clip(self.altitude_radii, MIN_ALTITUDE_RADII, MAX_ALTITUDE_RADII)
        )
