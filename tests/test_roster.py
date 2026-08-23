from __future__ import annotations

from globe_vis.app.roster import EMPTY_VALUE, ROSTER_COLUMNS, roster_rows
from globe_vis.data.track import TrackObservation, TrackPoint, TrackStore


def store_with(*aircraft: tuple[str, str, str], altitude_m: float = 10_000.0) -> TrackStore:
    """A store built from (icao, callsign, type) triples."""
    store = TrackStore()
    for icao_address, callsign, type_icao in aircraft:
        store.ingest(TrackObservation(
            icao_address=icao_address,
            point=TrackPoint(
                time_ms=0.0, latitude_deg=51.5, longitude_deg=-0.12, altitude_m=altitude_m
            ),
            callsign=callsign,
            aircraft_type_icao=type_icao,
        ))
    return store


def test_a_row_carries_one_cell_per_column():
    rows = roster_rows(store_with(("ABC123", "BAW123", "A320")))
    assert len(rows[0].cells) == len(ROSTER_COLUMNS)


def test_rows_are_formatted_for_display():
    rows = roster_rows(store_with(("ABC123", "BAW123", "A320"), altitude_m=11_582.0))
    assert rows[0].icao_address == "ABC123"
    assert rows[0].cells == ("BAW123", "A320", "11,582 m")


def test_callsigns_sort_alphabetically():
    rows = roster_rows(store_with(
        ("AAA111", "DLH400", "B738"),
        ("BBB222", "AFR22", "A359"),
        ("CCC333", "BAW123", "A320"),
    ))
    assert [row.callsign for row in rows] == ["AFR22", "BAW123", "DLH400"]


def test_unnamed_aircraft_sort_to_the_bottom():
    """A list whose named entries are separated by hex addresses is harder to
    scan than one with the anonymous tail at the end."""
    rows = roster_rows(store_with(
        ("ZZZ999", "", ""),
        ("AAA111", "BAW123", "A320"),
    ))
    assert [row.callsign for row in rows] == ["BAW123", "ZZZ999"]


def test_an_unnamed_aircraft_falls_back_to_its_address():
    rows = roster_rows(store_with(("ZZZ999", "", "")))
    assert rows[0].callsign == "ZZZ999"
    assert rows[0].aircraft_type == EMPTY_VALUE


def test_the_order_does_not_change_as_aircraft_move():
    """Ordering by anything live would have rows swapping under the cursor every
    second, which makes the list unusable for selecting from."""
    store = store_with(("AAA111", "BAW123", "A320"), ("BBB222", "AFR22", "A359"))
    before = [row.icao_address for row in roster_rows(store)]

    store.ingest(TrackObservation(
        icao_address="AAA111",
        point=TrackPoint(time_ms=1.0, latitude_deg=0.0, longitude_deg=0.0, altitude_m=1_000.0),
        callsign="BAW123",
    ))
    assert [row.icao_address for row in roster_rows(store)] == before


def test_an_empty_store_makes_an_empty_list():
    assert roster_rows(TrackStore()) == []
