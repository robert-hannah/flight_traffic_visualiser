from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from globe_vis.geodesy.wgs84 import geodetic_to_ecef_m

NORTH_INDEX, EAST_INDEX, DOWN_INDEX = 0, 1, 2


def ned_basis(latitude_rad: float, longitude_rad: float) -> NDArray[np.float64]:
    """Build the North-East-Down basis at a geodetic point, shape (3, 3).

    Columns are the north, east and down unit vectors expressed in ECEF, so the
    matrix maps an NED vector to ECEF and its transpose does the reverse. Down is
    the inward ellipsoid normal, not the direction to the centre.
    """
    sin_latitude, cos_latitude = np.sin(latitude_rad), np.cos(latitude_rad)
    sin_longitude, cos_longitude = np.sin(longitude_rad), np.cos(longitude_rad)
    north = np.array([-sin_latitude * cos_longitude, -sin_latitude * sin_longitude, cos_latitude])
    east = np.array([-sin_longitude, cos_longitude, 0.0])
    down = np.array([-cos_latitude * cos_longitude, -cos_latitude * sin_longitude, -sin_latitude])
    return np.column_stack([north, east, down])


def body_to_ned_rotation(
    heading_rad: float, pitch_rad: float, roll_rad: float
) -> NDArray[np.float64]:
    """Rotation from body axes to local NED, shape (3, 3).

    Body axes are x forward through the nose, y right along the starboard wing,
    z down. Angles are the aviation convention: heading clockwise from north,
    pitch nose-up positive, roll right-wing-down positive, applied in that order.

    NED is the frame this convention is defined in, so the rotation is exactly
    yaw-pitch-roll with nothing to reconcile - which is most of the reason the
    whole application works in NED rather than ENU.
    """
    sin_heading, cos_heading = np.sin(heading_rad), np.cos(heading_rad)
    sin_pitch, cos_pitch = np.sin(pitch_rad), np.cos(pitch_rad)
    sin_roll, cos_roll = np.sin(roll_rad), np.cos(roll_rad)

    yaw_about_down = np.array([
        [cos_heading, -sin_heading, 0.0],
        [sin_heading, cos_heading, 0.0],
        [0.0, 0.0, 1.0],
    ])
    pitch_about_east = np.array([
        [cos_pitch, 0.0, sin_pitch],
        [0.0, 1.0, 0.0],
        [-sin_pitch, 0.0, cos_pitch],
    ])
    roll_about_nose = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cos_roll, -sin_roll],
        [0.0, sin_roll, cos_roll],
    ])
    return yaw_about_down @ pitch_about_east @ roll_about_nose


@dataclass(frozen=True)
class NedFrame:
    """A local North-East-Down frame anchored at one geodetic origin, in metres.

    Exists because orbit maths is natural in it - vertical is a frame axis and
    roll cannot accumulate - and because aircraft attitude is defined in NED, so
    nothing has to be reconciled at the boundary.

    The basis rotates with the origin's latitude and longitude, so moving the
    origin is a rotation as well as a translation; `rebase` is the only supported
    way to do it, and callers must re-derive any local coordinates they hold.
    """

    origin_latitude_rad: float
    origin_longitude_rad: float
    origin_height_m: float = 0.0

    @property
    def origin_ecef_m(self) -> NDArray[np.float64]:
        """Frame origin in ECEF metres, shape (3,)."""
        return geodetic_to_ecef_m(
            self.origin_latitude_rad, self.origin_longitude_rad, self.origin_height_m
        )[0]

    @property
    def basis(self) -> NDArray[np.float64]:
        """NED-to-ECEF rotation at the origin, shape (3, 3)."""
        return ned_basis(self.origin_latitude_rad, self.origin_longitude_rad)

    def ecef_to_ned_m(self, points_ecef_m: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert ECEF metres to frame-local NED metres, shape (N, 3)."""
        # Row vectors times the basis is the same as basis-transpose times each
        # column vector, without transposing the whole array.
        return (np.atleast_2d(points_ecef_m) - self.origin_ecef_m) @ self.basis

    def ned_to_ecef_m(self, points_ned_m: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert frame-local NED metres back to ECEF metres, shape (N, 3)."""
        return np.atleast_2d(points_ned_m) @ self.basis.T + self.origin_ecef_m

    def rebase(self, latitude_rad: float, longitude_rad: float, height_m: float = 0.0) -> NedFrame:
        """Return a new frame at a different origin. Callers must re-derive any
        local coordinates they hold, since the basis has rotated."""
        return NedFrame(latitude_rad, longitude_rad, height_m)


@dataclass(frozen=True)
class GeodeticPlacement:
    """Where something is and which way it is pointing, in absolute terms.

    Stored geodetically rather than as local coordinates because local
    coordinates only mean anything against one frame, and the frame moves.
    """

    latitude_rad: float
    longitude_rad: float
    height_m: float
    heading_rad: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0

    def matrix_in(self, frame: NedFrame) -> NDArray[np.float64]:
        """The body-to-frame transform for this pose, shape (4, 4)."""
        return placement_matrix(
            frame, self.latitude_rad, self.longitude_rad, self.height_m,
            self.heading_rad, self.pitch_rad, self.roll_rad,
        )


def placement_matrix(
    frame: NedFrame,
    latitude_rad: float,
    longitude_rad: float,
    height_m: float,
    heading_rad: float = 0.0,
    pitch_rad: float = 0.0,
    roll_rad: float = 0.0,
) -> NDArray[np.float64]:
    """Body-to-frame transform for something at a geodetic pose, shape (4, 4).

    This is the whole of aircraft placement: geometry stays in body-frame metres
    about its own origin, and this matrix puts it in the world. Baking the
    position into vertices instead would reintroduce the float32 quantisation the
    two-frame design exists to avoid.

    Note the attitude uses the NED basis at the AIRCRAFT, not at the frame
    origin - the two differ by however far apart they are, which is what makes a
    rebase a rotation rather than a shift.
    """
    position_ecef_m = geodetic_to_ecef_m(latitude_rad, longitude_rad, height_m)[0]

    rotation_body_to_ecef = (
        ned_basis(latitude_rad, longitude_rad)
        @ body_to_ned_rotation(heading_rad, pitch_rad, roll_rad)
    )
    matrix = np.eye(4)
    matrix[:3, :3] = frame.basis.T @ rotation_body_to_ecef
    matrix[:3, 3] = frame.ecef_to_ned_m(position_ecef_m)[0]
    return matrix
