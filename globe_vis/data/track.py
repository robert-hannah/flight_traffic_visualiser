from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

# 600 points at the ~1 Hz ADS-B rate is ten minutes of trail, about 140 km of
# ground track at cruise. Chosen for how it reads from orbit: at 12,000 km that
# is only a few pixels, and a shorter history disappears behind the aircraft
# symbol entirely. Beyond this the cost of rebuilding every trail each update
# starts to matter for a fleet of several hundred.
DEFAULT_TRAIL_LENGTH_POINTS = 600


@dataclass(frozen=True)
class TrackPoint:
    """One position report for one aircraft.

    Fields mirror what ADS-B actually provides, so nothing here is derived -
    heading, pitch and roll are computed separately in `data.pose`.
    """

    time_s: float
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    ground_track_deg: float = 0.0
    ground_speed_mps: float = 0.0
    vertical_rate_mps: float = 0.0


@dataclass(frozen=True)
class TrackObservation:
    """A position report tagged with the identity of the aircraft it came from."""

    icao_address: str
    point: TrackPoint
    callsign: str = ""
    aircraft_type_icao: str = ""


@dataclass
class Track:
    """One aircraft and its recent position history."""

    icao_address: str
    callsign: str = ""
    aircraft_type_icao: str = ""
    history: deque[TrackPoint] = field(default_factory=lambda: deque(maxlen=DEFAULT_TRAIL_LENGTH_POINTS))

    @property
    def latest(self) -> TrackPoint | None:
        """Most recent position report, or None if the track is empty."""
        return self.history[-1] if self.history else None

    def append(self, point: TrackPoint) -> None:
        """Add a position report, dropping the oldest once the trail is full."""
        self.history.append(point)

    def history_geodetic(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """History as (latitude_rad, longitude_rad, altitude_m) arrays of shape (N,).

        Radians because everything downstream of here feeds the ECEF conversion.
        """
        latitudes_deg = np.array([point.latitude_deg for point in self.history])
        longitudes_deg = np.array([point.longitude_deg for point in self.history])
        altitudes_m = np.array([point.altitude_m for point in self.history])
        return np.radians(latitudes_deg), np.radians(longitudes_deg), altitudes_m


class TrackStore:
    """All known aircraft, keyed by ICAO 24-bit address.

    Observations create a track on first sight, so callers never check for
    existence. Identity fields are refreshed on every observation because
    callsign arrives in a different ADS-B message type from position and may
    turn up several reports late.
    """

    def __init__(self, trail_length_points: int = DEFAULT_TRAIL_LENGTH_POINTS):
        self._trail_length_points = trail_length_points
        self._tracks: dict[str, Track] = {}

    def __len__(self) -> int:
        return len(self._tracks)

    def __contains__(self, icao_address: str) -> bool:
        return icao_address in self._tracks

    def __iter__(self):
        return iter(self._tracks.values())

    def get(self, icao_address: str) -> Track | None:
        """Look up one track, or None if that aircraft has not been seen."""
        return self._tracks.get(icao_address)

    def ingest(self, observation: TrackObservation) -> Track:
        """Add one observation, creating the track if this aircraft is new."""
        track = self._tracks.get(observation.icao_address)
        if track is None:
            track = Track(
                icao_address=observation.icao_address,
                history=deque(maxlen=self._trail_length_points),
            )
            self._tracks[observation.icao_address] = track

        if observation.callsign:
            track.callsign = observation.callsign
        if observation.aircraft_type_icao:
            track.aircraft_type_icao = observation.aircraft_type_icao

        track.append(observation.point)
        return track

    def ingest_all(self, observations) -> None:
        """Add a batch of observations."""
        for observation in observations:
            self.ingest(observation)

    def drop_stale(self, now_s: float, timeout_s: float = 60.0) -> list[str]:
        """Remove tracks with no report in `timeout_s`, returning their addresses.

        Aircraft leave coverage without announcing it; without this they hang in
        the scene forever at their last known position.
        """
        stale_addresses = [
            address for address, track in self._tracks.items()
            if track.latest is not None and now_s - track.latest.time_s > timeout_s
        ]
        for address in stale_addresses:
            del self._tracks[address]
        return stale_addresses
