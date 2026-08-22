from __future__ import annotations

import numpy as np

from globe_vis.data.pose import pose_from_track
from globe_vis.data.track import Track

# SI throughout, matching the store and every other readout in the application.
# ADS-B reports feet and knots on the wire, so a live feed converts on the way in
# rather than the display converting back out.
EMPTY_VALUE = "—"

# Field order, top to bottom. Identity first, then where, then how fast: the order
# someone reads them in when checking a track is the one they are asked in.
FIELD_LABELS = (
    "CALLSIGN", "ICAO", "TYPE", "LATITUDE", "LONGITUDE",
    "ALTITUDE", "GROUND SPD", "TRACK", "VERT SPD", "BANK",
)

# What the hover card shows, on top of the identity in its heading. Deliberately
# short: it sits over the map under the cursor, so anything that does not answer
# "what is that one?" is in the way of the thing being looked at. The rest is a
# click away in the telemetry panel.
HOVER_FIELD_LABELS = ("TYPE", "ALTITUDE", "GROUND SPD", "TRACK")


def _format_latitude(latitude_deg: float) -> str:
    return f"{abs(latitude_deg):.4f}° {'N' if latitude_deg >= 0.0 else 'S'}"


def _format_longitude(longitude_deg: float) -> str:
    return f"{abs(longitude_deg):.4f}° {'E' if longitude_deg >= 0.0 else 'W'}"


def telemetry_rows(track: Track | None) -> list[tuple[str, str]]:
    """Label and value for every telemetry field, in display order.

    Always returns the full set of fields, with placeholders when nothing is
    focused: a panel whose rows appear and disappear is one you have to re-read
    from the top every time it changes.

    Attitude is estimated rather than reported - ADS-B carries none - so bank
    comes from the same coordinated-turn relation the airframes are drawn with.
    """
    if track is None or track.latest is None:
        return [(label, EMPTY_VALUE) for label in FIELD_LABELS]

    latest = track.latest
    history = track.history
    pose = pose_from_track(history[-2] if len(history) > 1 else None, latest)
    bank_deg = np.degrees(pose.roll_rad)
    bank_direction = "L" if bank_deg < 0.0 else "R"

    return [
        ("CALLSIGN", track.callsign or EMPTY_VALUE),
        ("ICAO", track.icao_address),
        ("TYPE", track.aircraft_type_icao or EMPTY_VALUE),
        ("LATITUDE", _format_latitude(latest.latitude_deg)),
        ("LONGITUDE", _format_longitude(latest.longitude_deg)),
        ("ALTITUDE", f"{latest.altitude_m:,.0f} m"),
        ("GROUND SPD", f"{latest.ground_speed_mps:,.0f} m/s"),
        ("TRACK", f"{latest.ground_track_deg:.0f}°"),
        # One decimal, because a climb rate rounds to zero at whole m/s.
        ("VERT SPD", f"{latest.vertical_rate_mps:+.1f} m/s"),
        ("BANK", f"{abs(bank_deg):.0f}° {bank_direction}" if abs(bank_deg) >= 0.5 else "LEVEL"),
    ]


def hover_title(track: Track | None) -> str:
    """What to head the hover card with: the callsign, or the ICAO address.

    Never blank. An aircraft with no callsign yet is still a specific aircraft,
    and a card with an empty heading reads as a bug rather than as missing data.
    """
    if track is None:
        return EMPTY_VALUE
    return track.callsign or track.icao_address


def hover_summary_rows(track: Track | None) -> list[tuple[str, str]]:
    """The few fields worth reading without clicking, in display order.

    Formatted by `telemetry_rows` and then narrowed, rather than formatted again
    here: the same quantity showing different text in the card and the panel is
    the sort of thing nobody notices until they are comparing two aircraft.
    """
    formatted = dict(telemetry_rows(track))
    return [(label, formatted[label]) for label in HOVER_FIELD_LABELS]
