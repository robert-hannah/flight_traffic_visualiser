from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Protocol, Sequence, runtime_checkable

import numpy as np

from globe_vis.data.track import TrackObservation, TrackPoint

# Spherical mean radius. Only the synthetic source uses it, and fake traffic does
# not need to sit on the ellipsoid to a millimetre.
EARTH_MEAN_RADIUS_M = 6_371_008.8


@runtime_checkable
class TrackSource(Protocol):
    """Anything that produces position reports.

    Three implementations are expected: live ADS-B, file replay and synthetic.
    Replay is not optional - an airgapped development machine has no live feed.
    """

    def poll(self, time_ms: int) -> list[TrackObservation]:
        """Return all reports available at `time_ms`, oldest first. Never blocks.

        `time_ms` is milliseconds since the Unix epoch, and so is every timestamp
        on the way out. Converting to that scale is the source's job - a
        recording counting from zero re-stamps to now, a feed carrying seconds
        multiplies - because it is the only layer that knows what its own clock
        meant. Downstream compares, sorts and expires reports from every feed
        together, and can only do that if they already agree.
        """
        ...


def _step_great_circle(
    latitude_rad: float, longitude_rad: float, bearing_rad: float, distance_m: float
) -> tuple[float, float, float]:
    """Advance along a great circle, returning (latitude_rad, longitude_rad, bearing_rad).

    The returned bearing is the track at the new point, which differs from the
    starting bearing because the meridians converge - small per step, but it
    accumulates over a long leg.
    """
    angular_distance_rad = distance_m / EARTH_MEAN_RADIUS_M
    sin_start_lat, cos_start_lat = np.sin(latitude_rad), np.cos(latitude_rad)
    sin_step, cos_step = np.sin(angular_distance_rad), np.cos(angular_distance_rad)

    end_latitude_rad = np.arcsin(
        sin_start_lat * cos_step + cos_start_lat * sin_step * np.cos(bearing_rad)
    )
    longitude_change_rad = np.arctan2(
        np.sin(bearing_rad) * sin_step * cos_start_lat,
        cos_step - sin_start_lat * np.sin(end_latitude_rad),
    )
    end_longitude_rad = longitude_rad + longitude_change_rad

    # Bearing at the destination, taken as the reverse of the back-bearing.
    end_bearing_rad = np.arctan2(
        np.sin(longitude_change_rad) * cos_start_lat,
        cos_start_lat * np.sin(end_latitude_rad) * np.cos(longitude_change_rad)
        - sin_start_lat * np.cos(end_latitude_rad),
    )
    return float(end_latitude_rad), float(end_longitude_rad), float(end_bearing_rad)


@dataclass
class SyntheticFlight:
    """One fake aircraft flying a constant-rate turn at a constant speed.

    Mutable: `advance` integrates it forward, since a constant turn rate has no
    convenient closed form and the point is plausible motion, not accuracy.
    """

    icao_address: str
    callsign: str
    aircraft_type_icao: str
    latitude_deg: float
    longitude_deg: float
    ground_track_deg: float
    ground_speed_mps: float
    altitude_m: float
    turn_rate_deg_s: float = 0.0
    vertical_rate_mps: float = 0.0
    # Cruise band the aircraft oscillates within, so climbs and descents keep
    # exercising pitch without anyone drifting into space.
    min_altitude_m: float = 9_000.0
    max_altitude_m: float = 11_600.0

    def advance(self, elapsed_s: float) -> None:
        """Integrate the flight forward by `elapsed_s` seconds."""
        self.ground_track_deg = (self.ground_track_deg + self.turn_rate_deg_s * elapsed_s) % 360.0
        latitude_rad, longitude_rad, track_rad = _step_great_circle(
            np.radians(self.latitude_deg),
            np.radians(self.longitude_deg),
            np.radians(self.ground_track_deg),
            self.ground_speed_mps * elapsed_s,
        )
        self.latitude_deg = float(np.degrees(latitude_rad))
        # Keep longitude in (-180, 180] so trails do not wander off the texture.
        self.longitude_deg = float((np.degrees(longitude_rad) + 180.0) % 360.0 - 180.0)
        self.ground_track_deg = float(np.degrees(track_rad) % 360.0)

        self.altitude_m += self.vertical_rate_mps * elapsed_s
        if not self.min_altitude_m <= self.altitude_m <= self.max_altitude_m:
            self.altitude_m = float(np.clip(self.altitude_m, self.min_altitude_m, self.max_altitude_m))
            self.vertical_rate_mps = -self.vertical_rate_mps

    def observe(self, time_ms: int) -> TrackObservation:
        """Snapshot the current state as a position report."""
        return TrackObservation(
            icao_address=self.icao_address,
            callsign=self.callsign,
            aircraft_type_icao=self.aircraft_type_icao,
            point=TrackPoint(
                time_ms=time_ms,
                latitude_deg=self.latitude_deg,
                longitude_deg=self.longitude_deg,
                altitude_m=self.altitude_m,
                ground_track_deg=self.ground_track_deg,
                ground_speed_mps=self.ground_speed_mps,
                vertical_rate_mps=self.vertical_rate_mps,
            ),
        )


# Enough type variety to exercise the size-class lookup later, with realistic
# cruise speeds in m/s (roughly 460-490 kt true).
_SYNTHETIC_TYPES = ("A320", "B738", "A359", "B77W", "E190", "A388")
_SYNTHETIC_AIRLINE_PREFIXES = ("BAW", "DLH", "AFR", "KLM", "UAE", "SIA")


@dataclass
class SyntheticTrackSource:
    """Deterministic fake traffic, for development with no feed available.

    Reports at a fixed interval regardless of how often `poll` is called, so the
    consumer sees the same ragged 1 Hz arrival pattern a live feed produces.
    """

    flights: list[SyntheticFlight]
    report_interval_s: float = 1.0
    _last_report_time_ms: int | None = field(default=None, init=False, repr=False)

    @classmethod
    def random_fleet(
        cls,
        aircraft_count: int = 40,
        seed: int = 0,
        centre_latitude_deg: float = 51.5,
        centre_longitude_deg: float = -0.12,
        spread_deg: float = 8.0,
        report_interval_s: float = 1.0,
    ) -> SyntheticTrackSource:
        """Scatter aircraft around a centre point. Seeded, so runs are repeatable."""
        rng = np.random.default_rng(seed)
        flights = []
        for index in range(aircraft_count):
            flights.append(SyntheticFlight(
                icao_address=f"{rng.integers(0, 0xFFFFFF):06X}",
                callsign=f"{_SYNTHETIC_AIRLINE_PREFIXES[index % len(_SYNTHETIC_AIRLINE_PREFIXES)]}"
                         f"{rng.integers(100, 999)}",
                aircraft_type_icao=_SYNTHETIC_TYPES[index % len(_SYNTHETIC_TYPES)],
                latitude_deg=centre_latitude_deg + float(rng.uniform(-spread_deg, spread_deg)),
                longitude_deg=centre_longitude_deg + float(rng.uniform(-spread_deg, spread_deg)),
                ground_track_deg=float(rng.uniform(0.0, 360.0)),
                ground_speed_mps=float(rng.uniform(220.0, 250.0)),
                altitude_m=float(rng.uniform(9_500.0, 11_300.0)),
                # Most aircraft hold a track; a third are in a lazy turn so roll
                # is exercised. 0.3 deg/s is a shallow bank at cruise.
                turn_rate_deg_s=float(rng.choice([0.0, 0.0, 0.3, -0.3])),
                vertical_rate_mps=float(rng.choice([0.0, 0.0, 4.0, -4.0])),
            ))
        return cls(flights=flights, report_interval_s=report_interval_s)

    def poll(self, time_ms: int) -> list[TrackObservation]:
        """Advance the fleet to `time_ms` and report, if an interval has elapsed."""
        if self._last_report_time_ms is None:
            self._last_report_time_ms = time_ms
            return [flight.observe(time_ms) for flight in self.flights]

        # Epoch milliseconds in, an integration step in seconds out.
        elapsed_s = (time_ms - self._last_report_time_ms) / 1000.0
        if elapsed_s < self.report_interval_s:
            return []

        self._last_report_time_ms = time_ms
        for flight in self.flights:
            flight.advance(elapsed_s)
        return [flight.observe(time_ms) for flight in self.flights]


def _restamped(observation: TrackObservation, offset_ms: int) -> TrackObservation:
    """Shift one recorded report onto the caller's clock."""
    return replace(
        observation, point=replace(observation.point, time_ms=observation.point.time_ms + offset_ms)
    )


def observation_to_dict(observation: TrackObservation) -> dict:
    """Flatten an observation into the one-line JSON record `ReplayTrackSource` reads.

    Keys are abbreviated because there is one per report per aircraft per second
    and the file is read by eye often enough to want it on one line:

        t_ms     epoch milliseconds        lat_deg  latitude
        icao     24-bit address, hex       lon_deg  longitude
        callsign flight number             alt_m    altitude above the ellipsoid
        type     ICAO type, e.g. A320      trk_deg  ground track, true north
                                           gs_mps   ground speed
                                           vs_mps   vertical rate, climb positive

    The last three are what `data.pose` turns into yaw, pitch and roll - see
    `TrackPoint` for what each one does and does not mean.
    """
    point = observation.point
    return {
        "t_ms": point.time_ms,
        "icao": observation.icao_address,
        "callsign": observation.callsign,
        "type": observation.aircraft_type_icao,
        "lat_deg": point.latitude_deg,
        "lon_deg": point.longitude_deg,
        "alt_m": point.altitude_m,
        "trk_deg": point.ground_track_deg,
        "gs_mps": point.ground_speed_mps,
        "vs_mps": point.vertical_rate_mps,
    }


def observation_from_dict(record: dict) -> TrackObservation:
    """Rebuild an observation from one JSON record."""
    return TrackObservation(
        icao_address=record["icao"],
        callsign=record.get("callsign", ""),
        aircraft_type_icao=record.get("type", ""),
        point=TrackPoint(
            time_ms=int(record["t_ms"]),
            latitude_deg=record["lat_deg"],
            longitude_deg=record["lon_deg"],
            altitude_m=record["alt_m"],
            ground_track_deg=record.get("trk_deg", 0.0),
            ground_speed_mps=record.get("gs_mps", 0.0),
            vertical_rate_mps=record.get("vs_mps", 0.0),
        ),
    )


def write_jsonl(path: Path | str, observations: Iterable[TrackObservation]) -> None:
    """Write observations as JSON Lines, the format `ReplayTrackSource` expects."""
    with Path(path).open("w", encoding="utf-8") as handle:
        for observation in observations:
            handle.write(json.dumps(observation_to_dict(observation)) + "\n")


class ReplayTrackSource:
    """Replays a recorded JSON Lines file in its original timing.

    The recording's own clock is anchored to the first `poll`, so a file recorded
    at any wall-clock time plays back from the moment the app starts - and the
    reports it hands out are **re-stamped to the epoch clock it is polled on**,
    not to the times in the file. Two reasons, and the first alone settles it:

    - A recording is old by definition. Handing out its original timestamps
      would present every aircraft as hours or days stale, and the staleness
      sweep would delete the lot on the first tick.
    - Timestamps only mean anything if all feeds share a scale. Re-stamping here
      is what lets a replay sit in a merged view beside a live feed.

    Looping re-anchors, so the reports keep advancing rather than jumping back a
    recording's length every time it comes round.
    """

    def __init__(self, path: Path | str, loop: bool = False):
        with Path(path).open(encoding="utf-8") as handle:
            records = [observation_from_dict(json.loads(line)) for line in handle if line.strip()]
        # Sorted so a file written out of order still replays chronologically.
        self._observations: Sequence[TrackObservation] = sorted(
            records, key=lambda observation: observation.point.time_ms
        )
        self._loop = loop
        self._cursor = 0
        self._poll_start_time_ms: int | None = None

    def __len__(self) -> int:
        return len(self._observations)

    @property
    def duration_s(self) -> float:
        """Span of the recording in seconds; zero if it holds fewer than two reports."""
        if len(self._observations) < 2:
            return 0.0
        span_ms = self._observations[-1].point.time_ms - self._observations[0].point.time_ms
        return span_ms / 1000.0

    def poll(self, time_ms: int) -> list[TrackObservation]:
        """Return every report reached since the last call, stamped for `time_ms`."""
        if not self._observations:
            return []
        if self._poll_start_time_ms is None:
            self._poll_start_time_ms = time_ms

        recording_start_ms = self._observations[0].point.time_ms
        # What to add to a recorded timestamp to place it on the caller's clock.
        # Constant within a pass, so the gaps between reports come through
        # exactly as recorded - which pitch and roll are estimated from.
        offset_ms = self._poll_start_time_ms - recording_start_ms
        playback_time_ms = time_ms - offset_ms

        due: list[TrackObservation] = []
        while (self._cursor < len(self._observations)
               and self._observations[self._cursor].point.time_ms <= playback_time_ms):
            due.append(_restamped(self._observations[self._cursor], offset_ms))
            self._cursor += 1

        if self._loop and self._cursor >= len(self._observations):
            # Re-anchor, or the next pass hands out timestamps a recording's
            # length in the past and the staleness sweep deletes the aircraft
            # just as they come round again.
            self._cursor = 0
            self._poll_start_time_ms = time_ms
        return due
