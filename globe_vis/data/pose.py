from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from globe_vis.data.track import TrackPoint

STANDARD_GRAVITY_MPS2 = 9.80665

# Airliners are certified well beyond this, but 1 Hz ADS-B track angle is quantised
# and noisy, so a differenced turn rate can spike. Clamping is cheaper than filtering
# and the error only shows as a slightly lazy roll into a turn.
MAX_BANK_ANGLE_RAD = np.radians(35.0)
MAX_PITCH_ANGLE_RAD = np.radians(20.0)

# Below this the aircraft is effectively stationary and the pitch and roll
# relations both divide by something meaningless.
MIN_SPEED_FOR_ATTITUDE_MPS = 20.0


@dataclass(frozen=True)
class AircraftPose:
    """Attitude in the local NED frame, as consumed by `frames.body_to_ned_rotation`."""

    heading_rad: float
    pitch_rad: float
    roll_rad: float


def wrap_to_pi(angle_rad: float) -> float:
    """Wrap an angle to [-pi, pi). Used so a turn through north differences correctly."""
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def pose_from_track(previous: TrackPoint | None, current: TrackPoint) -> AircraftPose:
    """Estimate attitude from ADS-B, which reports none of it directly.

    heading  <- ground track, ignoring crab
    pitch    <- asin(vertical_rate / speed)
    roll     <- coordinated-turn relation tan(roll) = turn_rate * speed / g

    All three are approximations, and all three are far better than drawing every
    aircraft level and pointing along track. `previous` may be None on the first
    report, in which case roll is zero because turn rate needs two samples.
    """
    heading_rad = np.radians(current.ground_track_deg)
    speed_mps = current.ground_speed_mps

    if speed_mps < MIN_SPEED_FOR_ATTITUDE_MPS:
        return AircraftPose(heading_rad=heading_rad, pitch_rad=0.0, roll_rad=0.0)

    # Ground speed stands in for true airspeed: the difference is the wind, which
    # ADS-B does not carry.
    pitch_rad = float(np.arcsin(np.clip(current.vertical_rate_mps / speed_mps, -1.0, 1.0)))
    pitch_rad = float(np.clip(pitch_rad, -MAX_PITCH_ANGLE_RAD, MAX_PITCH_ANGLE_RAD))

    roll_rad = 0.0
    if previous is not None:
        elapsed_s = current.time_s - previous.time_s
        if elapsed_s > 0.0:
            track_change_rad = wrap_to_pi(
                np.radians(current.ground_track_deg - previous.ground_track_deg)
            )
            turn_rate_rad_s = track_change_rad / elapsed_s
            roll_rad = float(np.arctan(turn_rate_rad_s * speed_mps / STANDARD_GRAVITY_MPS2))
            roll_rad = float(np.clip(roll_rad, -MAX_BANK_ANGLE_RAD, MAX_BANK_ANGLE_RAD))

    return AircraftPose(heading_rad=float(heading_rad), pitch_rad=pitch_rad, roll_rad=roll_rad)
