from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# A short hop should feel instant, a jump across the world should not be a blur.
# Duration grows with the angle travelled, between these bounds.
MIN_DURATION_S = 0.35
MAX_DURATION_S = 1.3
SECONDS_PER_RADIAN = 0.45

# How much the camera climbs on the way. Multiplied by the angle travelled, so a
# nudge to the next aircraft stays flat while a jump to the far side of the
# planet arcs well out - which is the difference between reading the move and
# watching the ground smear past.
ARC_GAIN = 1.1

# Ceiling on the arc. Four radii frames the whole earth; climbing past it only
# shrinks the planet, which loses the sense of travel the arc exists to give. A
# camera already above this does not arc at all - it can see the destination
# already.
MAX_ARC_ALTITUDE_RADII = 4.0


def slerp(start_unit: NDArray[np.float64], end_unit: NDArray[np.float64], fraction: float):
    """Interpolate between two unit vectors along the great circle joining them.

    Angles rather than components, so the camera travels the short way round and
    keeps a constant angular rate - lerping the vectors would slow down in the
    middle and, at opposite points, collapse to nothing.
    """
    cosine = float(np.clip(np.dot(start_unit, end_unit), -1.0, 1.0))
    angle_rad = float(np.arccos(cosine))
    if angle_rad < 1.0e-9:
        return end_unit
    sine = np.sin(angle_rad)
    return (np.sin((1.0 - fraction) * angle_rad) * start_unit
            + np.sin(fraction * angle_rad) * end_unit) / sine


def ease(fraction: float) -> float:
    """Smoothstep: starts and stops at rest rather than jerking into motion."""
    clamped = float(np.clip(fraction, 0.0, 1.0))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def duration_for(angle_rad: float) -> float:
    """How long a move through this angle should take."""
    return float(np.clip(angle_rad * SECONDS_PER_RADIAN, MIN_DURATION_S, MAX_DURATION_S))


@dataclass(frozen=True)
class CameraFlight:
    """A camera moving itself from one place to another over a short interval.

    Holds only where it started. The destination is sampled fresh on every frame,
    because the destination is an aircraft and aircraft move - interpolating
    towards a snapshot would land the camera where the aircraft used to be.
    """

    start_direction_unit: NDArray[np.float64]
    start_altitude_radii: float
    start_time_s: float
    duration_s: float
    #: Natural log of the peak altitude multiplier, zero for a flat move.
    arc_height: float

    @classmethod
    def between(
        cls,
        start_direction_unit: NDArray[np.float64],
        start_altitude_radii: float,
        target_direction_unit: NDArray[np.float64],
        now_s: float,
    ) -> CameraFlight:
        """Plan a flight, taking its duration from the angle to be covered."""
        cosine = float(np.clip(np.dot(start_direction_unit, target_direction_unit), -1.0, 1.0))
        angle_rad = float(np.arccos(cosine))

        # Capped so a near-antipodal jump frames the earth rather than leaving it
        # a dot, and so a camera already high up simply flies straight across.
        headroom = max(MAX_ARC_ALTITUDE_RADII / max(start_altitude_radii, 1.0e-12), 1.0)
        arc_height = min(ARC_GAIN * angle_rad, float(np.log(headroom)))

        return cls(
            start_direction_unit=start_direction_unit,
            start_altitude_radii=start_altitude_radii,
            start_time_s=now_s,
            duration_s=duration_for(angle_rad),
            arc_height=arc_height,
        )

    def fraction_at(self, now_s: float) -> float:
        """Eased progress, 0 at the start and 1 once the flight is over."""
        if self.duration_s <= 0.0:
            return 1.0
        return ease((now_s - self.start_time_s) / self.duration_s)

    def is_finished(self, now_s: float) -> bool:
        """Whether the flight has run its course."""
        return now_s - self.start_time_s >= self.duration_s

    def sample(
        self, now_s: float, target_direction_unit: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float]:
        """Where the camera should be now: (direction, altitude in scene units).

        Altitude returns to where it started - the user's zoom level is theirs to
        choose - but arcs above it on the way, geometrically, so climbing and
        descending feel symmetric the way the wheel does.
        """
        fraction = self.fraction_at(now_s)
        direction_unit = slerp(self.start_direction_unit, target_direction_unit, fraction)
        altitude_radii = self.start_altitude_radii * float(
            np.exp(self.arc_height * np.sin(np.pi * fraction))
        )
        return direction_unit, altitude_radii
