from __future__ import annotations

import pytest

from globe_vis.app.telemetry import (
    EMPTY_VALUE,
    FIELD_LABELS,
    HOVER_FIELD_LABELS,
    hover_summary_rows,
    hover_title,
    telemetry_rows,
)
from globe_vis.data.track import TrackObservation, TrackPoint, TrackStore


def track_with(*points: TrackPoint, callsign: str = "BAW123", type_icao: str = "A320"):
    """A track built from the given reports, oldest first."""
    store = TrackStore()
    for point in points:
        store.ingest(TrackObservation(
            icao_address="ABC123", point=point, callsign=callsign, aircraft_type_icao=type_icao,
        ))
    return store.get("ABC123")


def cruise_point(time_ms: float = 0.0, **overrides) -> TrackPoint:
    fields = dict(
        time_ms=time_ms, latitude_deg=51.5, longitude_deg=-0.12, altitude_m=10_000.0,
        ground_track_deg=90.0, ground_speed_mps=230.0, vertical_rate_mps=0.0,
    )
    fields.update(overrides)
    return TrackPoint(**fields)


def value_for(rows, label: str) -> str:
    return dict(rows)[label]


def test_every_field_is_present_even_with_nothing_focused():
    """A panel whose rows come and go has to be re-read from the top each time."""
    rows = telemetry_rows(None)
    assert [label for label, _ in rows] == list(FIELD_LABELS)
    assert {value for _, value in rows} == {EMPTY_VALUE}


def test_the_field_order_never_changes():
    rows = telemetry_rows(track_with(cruise_point()))
    assert [label for label, _ in rows] == list(FIELD_LABELS)


def test_identity_fields_come_from_the_track():
    rows = telemetry_rows(track_with(cruise_point(), callsign="DLH400", type_icao="B738"))
    assert value_for(rows, "CALLSIGN") == "DLH400"
    assert value_for(rows, "ICAO") == "ABC123"
    assert value_for(rows, "TYPE") == "B738"


def test_a_missing_callsign_shows_a_placeholder_not_a_blank():
    rows = telemetry_rows(track_with(cruise_point(), callsign="", type_icao=""))
    assert value_for(rows, "CALLSIGN") == EMPTY_VALUE
    assert value_for(rows, "TYPE") == EMPTY_VALUE


def test_position_carries_its_hemisphere():
    rows = telemetry_rows(track_with(cruise_point(latitude_deg=-33.9, longitude_deg=151.2)))
    assert value_for(rows, "LATITUDE") == "33.9000° S"
    assert value_for(rows, "LONGITUDE") == "151.2000° E"


def test_altitude_and_speed_are_shown_in_si():
    """Same units as the store and as every other readout, so nothing has to be
    converted in the reader's head to compare two numbers on screen."""
    rows = telemetry_rows(track_with(cruise_point(altitude_m=10_000.0, ground_speed_mps=230.0)))
    assert value_for(rows, "ALTITUDE") == "10,000 m"
    assert value_for(rows, "GROUND SPD") == "230 m/s"


def test_vertical_speed_keeps_a_decimal():
    """Whole m/s would round a 4 m/s climb to nothing worth reading."""
    rows = telemetry_rows(track_with(cruise_point(vertical_rate_mps=4.2)))
    assert value_for(rows, "VERT SPD") == "+4.2 m/s"


def test_vertical_speed_is_signed_so_a_climb_reads_as_one():
    climbing = telemetry_rows(track_with(cruise_point(vertical_rate_mps=5.0)))
    assert value_for(climbing, "VERT SPD").startswith("+")

    descending = telemetry_rows(track_with(cruise_point(vertical_rate_mps=-5.0)))
    assert descending[8][1].startswith("-")


def test_level_flight_says_level_rather_than_zero_degrees():
    rows = telemetry_rows(track_with(cruise_point(0.0), cruise_point(1.0)))
    assert value_for(rows, "BANK") == "LEVEL"


def test_a_turn_shows_which_way_it_is_banking():
    """Attitude is estimated from the track rate - ADS-B carries none of it."""
    right = telemetry_rows(track_with(
        cruise_point(0.0, ground_track_deg=90.0), cruise_point(1.0, ground_track_deg=91.0)
    ))
    assert value_for(right, "BANK").endswith("R")

    left = telemetry_rows(track_with(
        cruise_point(0.0, ground_track_deg=90.0), cruise_point(1.0, ground_track_deg=89.0)
    ))
    assert value_for(left, "BANK").endswith("L")


def test_a_single_report_is_enough_to_show_a_position():
    """Attitude needs two reports; position should not wait for the second."""
    rows = telemetry_rows(track_with(cruise_point()))
    assert value_for(rows, "LATITUDE") == "51.5000° N"
    assert value_for(rows, "BANK") == "LEVEL"


# -- the hover card's subset --------------------------------------------------

def test_the_hover_card_shows_the_same_text_as_the_panel():
    """Two readouts disagreeing about one quantity is the sort of thing nobody
    notices until they are comparing aircraft."""
    track = track_with(cruise_point())
    panel = dict(telemetry_rows(track))

    for label, value in hover_summary_rows(track):
        assert value == panel[label]


def test_the_hover_card_shows_only_the_identifying_fields():
    rows = hover_summary_rows(track_with(cruise_point()))
    assert [label for label, _ in rows] == list(HOVER_FIELD_LABELS)


def test_the_hover_card_is_headed_by_the_callsign():
    assert hover_title(track_with(cruise_point())) == "BAW123"


def test_an_aircraft_with_no_callsign_is_headed_by_its_address():
    """Never blank: an unnamed aircraft is still a specific aircraft, and an empty
    heading reads as a bug rather than as missing data."""
    assert hover_title(track_with(cruise_point(), callsign="")) == "ABC123"


def test_hover_rows_survive_a_track_that_has_gone():
    """The hovered aircraft can age out between the pick and the repaint."""
    rows = hover_summary_rows(None)
    assert [value for _, value in rows] == [EMPTY_VALUE] * len(HOVER_FIELD_LABELS)
    assert hover_title(None) == EMPTY_VALUE


def test_formatting_needs_no_vtk_or_qt():
    """It lives in the command layer so it can be checked without a display."""
    import subprocess
    import sys
    from pathlib import Path

    probe = (
        "import sys; import globe_vis.app.telemetry; "
        "print([n for n in sys.modules "
        "if n.split('.')[0] in ('vtk', 'vtkmodules', 'pyvista', 'PySide6')])"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True, text=True, check=True,
    )
    assert completed.stdout.strip() == "[]"
