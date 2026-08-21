from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from globe_vis.cameras.derive import CameraPose
from globe_vis.geodesy.frames import body_to_ned_rotation
from globe_vis.geodesy.wgs84 import metres_to_radii

# How far ahead the focal point is put. Only the direction matters to VTK, and a
# few km keeps it clear of the near plane at any look angle.
FOCAL_DISTANCE_M = 5_000.0

# A pilot can turn their head a long way, but not past their own tail.
MAX_LOOK_AZIMUTH_DEG = 150.0
MAX_LOOK_ELEVATION_DEG = 80.0

# Where the eye sits in body axes: forward of the centre of gravity, and above
# it, which for a narrowbody puts it roughly on the flight deck. Metres, and z is
# DOWN, so a raised eye is negative. A per-type offset arrives with the model
# registry; until then one number beats pretending the pilot sits on the wing
# spar. The aircraft's own geometry is hidden in this view regardless, so the
# offset is about parallax with nearby traffic rather than about seeing out.
DEFAULT_EYE_OFFSET_BODY_M = (14.0, 0.0, -1.5)

# Narrower than a real cockpit's field of view, because a screen is not a
# windscreen: 60 degrees vertical reads as natural, wider looks fisheyed.
DEFAULT_FIELD_OF_VIEW_DEG = 60.0
MIN_FIELD_OF_VIEW_DEG = 20.0
MAX_FIELD_OF_VIEW_DEG = 90.0
ZOOM_STEP_PER_NOTCH = 1.12


@dataclass
class PilotCameraState:
    """Where the pilot is looking, as an offset from straight ahead.

    Held in BODY axes rather than as a world direction, so the view stays fixed
    relative to the airframe as it manoeuvres - look left and it stays left
    through a turn. It is also the structure a head position or a sensor's field
    of regard would slot into later.
    """

    look_azimuth_deg: float = 0.0
    look_elevation_deg: float = 0.0
    vertical_fov_deg: float = DEFAULT_FIELD_OF_VIEW_DEG
    eye_offset_body_m: tuple[float, float, float] = DEFAULT_EYE_OFFSET_BODY_M

    def zoom_by_notches(self, notches: float) -> None:
        """Narrow or widen the field of view; positive notches zoom in."""
        self.vertical_fov_deg *= ZOOM_STEP_PER_NOTCH ** (-notches)
        self.clamp()

    def clamp(self) -> None:
        """Apply the look constraints in place."""
        self.look_azimuth_deg = float(
            np.clip(self.look_azimuth_deg, -MAX_LOOK_AZIMUTH_DEG, MAX_LOOK_AZIMUTH_DEG)
        )
        self.look_elevation_deg = float(
            np.clip(self.look_elevation_deg, -MAX_LOOK_ELEVATION_DEG, MAX_LOOK_ELEVATION_DEG)
        )
        self.vertical_fov_deg = float(
            np.clip(self.vertical_fov_deg, MIN_FIELD_OF_VIEW_DEG, MAX_FIELD_OF_VIEW_DEG)
        )


def cockpit_pose(
    position_radii: NDArray[np.float64],
    ned_basis_at_aircraft: NDArray[np.float64],
    heading_rad: float,
    pitch_rad: float,
    roll_rad: float,
    state: PilotCameraState,
) -> CameraPose:
    """The view from the focus aircraft's cockpit, in scene units.

    A genuinely different parameterisation from the orbit camera rather than a
    configuration of it: position comes from the aircraft, orientation from its
    attitude composed with the look offset, and there is nothing to orbit.

    The look offset reuses the body-to-NED rotation because the composition is
    identical - yaw then pitch - only applied within body axes rather than to
    them. Roll is deliberately not offered: a pilot's head does not roll relative
    to the airframe, so the horizon tips with the aircraft, which is the point.
    """
    rotation_body_to_ecef = (
        ned_basis_at_aircraft @ body_to_ned_rotation(heading_rad, pitch_rad, roll_rad)
    )
    look_rotation = body_to_ned_rotation(
        np.radians(state.look_azimuth_deg), np.radians(state.look_elevation_deg), 0.0
    )

    nose_body = np.array([1.0, 0.0, 0.0])
    # Body up is negative down, the sign trap NED sets everywhere.
    up_body = np.array([0.0, 0.0, -1.0])
    forward_ecef = rotation_body_to_ecef @ (look_rotation @ nose_body)
    up_ecef = rotation_body_to_ecef @ (look_rotation @ up_body)

    # The eye offset rides the airframe, so it is rotated by the attitude but not
    # by where the pilot happens to be looking.
    eye_radii = position_radii + metres_to_radii(
        rotation_body_to_ecef @ np.array(state.eye_offset_body_m)
    )

    return CameraPose(
        position_radii=eye_radii,
        focal_point_radii=eye_radii + metres_to_radii(FOCAL_DISTANCE_M) * forward_ecef,
        up=up_ecef,
        vertical_fov_deg=state.vertical_fov_deg,
    )
