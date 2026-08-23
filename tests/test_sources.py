from __future__ import annotations

import numpy as np
import pytest

from globe_vis.data.sources import (
    EARTH_MEAN_RADIUS_M,
    ReplayTrackSource,
    SyntheticFlight,
    SyntheticTrackSource,
    TrackSource,
    _step_great_circle,
    write_jsonl,
)
from globe_vis.data.track import TrackStore


def level_flight(**overrides) -> SyntheticFlight:
    """A single fake aircraft heading east at cruise, with fields overridable."""
    fields = dict(
        icao_address="ABC123",
        callsign="BAW123",
        aircraft_type_icao="A320",
        latitude_deg=0.0,
        longitude_deg=0.0,
        ground_track_deg=90.0,
        ground_speed_mps=230.0,
        altitude_m=10_000.0,
    )
    fields.update(overrides)
    return SyntheticFlight(**fields)


def test_great_circle_step_north_from_the_equator():
    distance_m = EARTH_MEAN_RADIUS_M * np.radians(1.0)
    latitude_rad, longitude_rad, bearing_rad = _step_great_circle(0.0, 0.0, 0.0, distance_m)
    assert np.degrees(latitude_rad) == pytest.approx(1.0, abs=1.0e-9)
    assert np.degrees(longitude_rad) == pytest.approx(0.0, abs=1.0e-9)
    assert np.degrees(bearing_rad) == pytest.approx(0.0, abs=1.0e-9)


def test_great_circle_step_east_along_the_equator_keeps_its_bearing():
    """The equator is itself a great circle, so an easterly track stays easterly."""
    distance_m = EARTH_MEAN_RADIUS_M * np.radians(5.0)
    latitude_rad, longitude_rad, bearing_rad = _step_great_circle(
        0.0, 0.0, np.radians(90.0), distance_m
    )
    assert np.degrees(latitude_rad) == pytest.approx(0.0, abs=1.0e-9)
    assert np.degrees(longitude_rad) == pytest.approx(5.0, abs=1.0e-9)
    assert np.degrees(bearing_rad) == pytest.approx(90.0, abs=1.0e-9)


def test_great_circle_track_turns_as_the_meridians_converge():
    """Fly a long north-easterly leg at high latitude and the track angle drifts."""
    _, _, bearing_rad = _step_great_circle(
        np.radians(60.0), 0.0, np.radians(45.0), 1_000_000.0
    )
    assert np.degrees(bearing_rad) > 45.0 + 1.0


def test_flight_advances_by_speed_times_time():
    flight = level_flight()
    flight.advance(100.0)
    travelled_m = np.radians(flight.longitude_deg) * EARTH_MEAN_RADIUS_M
    assert travelled_m == pytest.approx(230.0 * 100.0, rel=1.0e-9)


def test_climb_reverses_at_the_top_of_the_band():
    flight = level_flight(altitude_m=11_500.0, vertical_rate_mps=4.0, max_altitude_m=11_600.0)
    flight.advance(60.0)
    assert flight.altitude_m == pytest.approx(11_600.0)
    assert flight.vertical_rate_mps == pytest.approx(-4.0)


def test_longitude_stays_wrapped_across_the_antimeridian():
    flight = level_flight(longitude_deg=179.9, ground_speed_mps=250.0)
    flight.advance(600.0)
    assert -180.0 < flight.longitude_deg <= 180.0
    assert flight.longitude_deg < 0.0


def test_synthetic_source_satisfies_the_protocol():
    assert isinstance(SyntheticTrackSource.random_fleet(aircraft_count=2), TrackSource)


def test_synthetic_source_reports_the_whole_fleet_on_first_poll():
    source = SyntheticTrackSource.random_fleet(aircraft_count=7, seed=3)
    observations = source.poll(0)
    assert len(observations) == 7
    assert len({observation.icao_address for observation in observations}) == 7


def test_synthetic_source_holds_its_report_interval():
    """A one-second interval against a clock counting milliseconds."""
    source = SyntheticTrackSource.random_fleet(aircraft_count=3, report_interval_s=1.0)
    source.poll(0)
    assert source.poll(500) == []
    assert len(source.poll(1200)) == 3


def test_synthetic_source_is_deterministic_for_a_seed():
    first = SyntheticTrackSource.random_fleet(aircraft_count=5, seed=42)
    second = SyntheticTrackSource.random_fleet(aircraft_count=5, seed=42)
    for time_ms in (0, 1000, 2000):
        assert first.poll(time_ms) == second.poll(time_ms)


def test_synthetic_traffic_feeds_the_store():
    source = SyntheticTrackSource.random_fleet(aircraft_count=4, seed=1)
    store = TrackStore()
    for time_ms in range(0, 5000, 1000):
        store.ingest_all(source.poll(time_ms))
    assert len(store) == 4
    assert all(len(track.history) == 5 for track in store)


def test_replay_round_trips_a_recording(tmp_path):
    source = SyntheticTrackSource.random_fleet(aircraft_count=3, seed=7)
    recorded = [item for time_ms in range(0, 4000, 1000) for item in source.poll(time_ms)]
    path = tmp_path / "traffic.jsonl"
    write_jsonl(path, recorded)

    replay = ReplayTrackSource(path)
    assert len(replay) == len(recorded)
    assert replay.duration_s == pytest.approx(3.0)

    # Polled on the same clock the recording was written against, so the
    # re-stamp is the identity and the round trip is exact.
    replayed = [item for time_ms in range(0, 4000, 1000) for item in replay.poll(time_ms)]
    assert replayed == recorded


def test_replay_releases_reports_in_recorded_time_not_all_at_once(tmp_path):
    """Anchored to the first poll, so a file recorded yesterday plays from now."""
    source = SyntheticTrackSource.random_fleet(aircraft_count=2, seed=2)
    recorded = [item for time_ms in range(0, 3000, 1000) for item in source.poll(time_ms)]
    path = tmp_path / "timed.jsonl"
    write_jsonl(path, recorded)

    # Poll clock starts at 1_000_000 ms while the recording starts at 0.
    replay = ReplayTrackSource(path)
    assert len(replay.poll(1_000_000)) == 2
    assert replay.poll(1_000_500) == []
    assert len(replay.poll(1_001_000)) == 2


def test_replay_can_loop(tmp_path):
    source = SyntheticTrackSource.random_fleet(aircraft_count=1, seed=5)
    recorded = [item for time_ms in range(0, 3000, 1000) for item in source.poll(time_ms)]
    path = tmp_path / "loop.jsonl"
    write_jsonl(path, recorded)

    replay = ReplayTrackSource(path, loop=True)
    for time_ms in range(0, 3000, 1000):
        replay.poll(time_ms)

    # Past the end, playback restarts from the first report rather than going quiet.
    after_wrap = replay.poll(3000)
    assert after_wrap
    first = after_wrap[0]
    assert first.icao_address == recorded[0].icao_address
    assert first.point.latitude_deg == recorded[0].point.latitude_deg
    # Re-stamped onto the moment the previous pass ended, rather than handed back
    # at its recorded timestamp - that would present the aircraft as a recording's
    # length stale and the sweep would delete it just as it came round again.
    assert first.point.time_ms >= recorded[-1].point.time_ms
    # And the pass keeps advancing from there.
    assert after_wrap[-1].point.time_ms > first.point.time_ms


def test_replay_of_an_empty_file_is_quiet(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    replay = ReplayTrackSource(path)
    assert replay.poll(0.0) == []
    assert replay.duration_s == 0.0
