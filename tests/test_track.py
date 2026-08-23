from __future__ import annotations

import numpy as np
import pytest

from globe_vis.data.track import TrackObservation, TrackPoint, TrackStore


def observation(
    icao_address: str = "ABC123",
    time_ms: float = 0.0,
    callsign: str = "",
    aircraft_type_icao: str = "",
    **point_overrides,
) -> TrackObservation:
    """One report over London at cruise, with any TrackPoint field overridable."""
    point_fields = dict(
        time_ms=time_ms, latitude_deg=51.5, longitude_deg=-0.12, altitude_m=10_000.0
    )
    point_fields.update(point_overrides)
    return TrackObservation(
        icao_address=icao_address,
        point=TrackPoint(**point_fields),
        callsign=callsign,
        aircraft_type_icao=aircraft_type_icao,
    )


def test_first_observation_creates_a_track():
    store = TrackStore()
    track = store.ingest(observation(callsign="BAW123", aircraft_type_icao="A320"))
    assert len(store) == 1
    assert "ABC123" in store
    assert track.callsign == "BAW123"
    assert track.aircraft_type_icao == "A320"


def test_later_observations_extend_the_same_track():
    store = TrackStore()
    store.ingest_all([observation(time_ms=0.0), observation(time_ms=1.0), observation(time_ms=2.0)])
    assert len(store) == 1
    assert len(store.get("ABC123").history) == 3
    assert store.get("ABC123").latest.time_ms == 2.0


def test_callsign_arriving_late_is_picked_up_without_clearing_it_again():
    """Callsign comes in a different ADS-B message from position, often later."""
    store = TrackStore()
    store.ingest(observation(time_ms=0.0))
    assert store.get("ABC123").callsign == ""
    store.ingest(observation(time_ms=1.0, callsign="DLH400"))
    store.ingest(observation(time_ms=2.0))
    assert store.get("ABC123").callsign == "DLH400"


def test_trail_length_is_bounded():
    store = TrackStore(trail_length_points=5)
    store.ingest_all([observation(time_ms=float(index)) for index in range(20)])
    history = store.get("ABC123").history
    assert len(history) == 5
    assert history[0].time_ms == 15.0


def test_history_comes_back_as_radians_for_the_ecef_conversion():
    store = TrackStore()
    store.ingest(observation(time_ms=0.0))
    latitudes_rad, longitudes_rad, altitudes_m = store.get("ABC123").history_geodetic()
    assert latitudes_rad == pytest.approx([np.radians(51.5)])
    assert longitudes_rad == pytest.approx([np.radians(-0.12)])
    assert altitudes_m == pytest.approx([10_000.0])


def test_empty_track_has_no_latest_point():
    store = TrackStore()
    assert store.get("NOPE") is None


def test_stale_tracks_are_dropped_and_fresh_ones_kept():
    """Timestamps are epoch milliseconds; the timeout stays a duration in seconds."""
    store = TrackStore()
    store.ingest(observation(icao_address="OLD001", time_ms=0))
    store.ingest(observation(icao_address="NEW001", time_ms=95_000))
    dropped = store.drop_stale(now_ms=100_000, timeout_s=60.0)
    assert dropped == ["OLD001"]
    assert "NEW001" in store and "OLD001" not in store
