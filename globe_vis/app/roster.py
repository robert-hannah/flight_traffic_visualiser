from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from globe_vis.data.track import Track

EMPTY_VALUE = "—"

# Column headings, in display order.
ROSTER_COLUMNS = ("CALLSIGN", "TYPE", "ALT")


@dataclass(frozen=True)
class RosterRow:
    """One aircraft as the list shows it, already formatted."""

    icao_address: str
    callsign: str
    aircraft_type: str
    altitude: str

    @property
    def cells(self) -> tuple[str, str, str]:
        """The row's values, matching ROSTER_COLUMNS."""
        return (self.callsign, self.aircraft_type, self.altitude)


def _sort_key(track: Track) -> tuple[int, str]:
    """Callsigns alphabetically, then anything unnamed by address.

    Unnamed aircraft sort last rather than interleaving, because a list whose
    named entries are separated by hex addresses is harder to scan than one with
    the anonymous tail at the bottom.
    """
    return (0, track.callsign) if track.callsign else (1, track.icao_address)


def roster_rows(tracks: Iterable[Track]) -> list[RosterRow]:
    """Every track as a formatted row, in a stable display order.

    Sorted by something that does not change from report to report. Ordering by
    anything live - range, altitude - would have rows swapping places under the
    cursor every second, which makes the list unusable for selecting from.
    """
    rows = []
    for track in sorted(tracks, key=_sort_key):
        latest = track.latest
        rows.append(RosterRow(
            icao_address=track.icao_address,
            callsign=track.callsign or track.icao_address,
            aircraft_type=track.aircraft_type_icao or EMPTY_VALUE,
            altitude=f"{latest.altitude_m:,.0f} m" if latest is not None else EMPTY_VALUE,
        ))
    return rows
