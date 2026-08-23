"""The composition root's own helpers - what `main.py` decides before wiring."""
from __future__ import annotations

import pytest

from main import (
    DEFAULT_DISPLAY_RATE_HZ,
    MAX_DISPLAY_RATE_HZ,
    MIN_DISPLAY_RATE_HZ,
    build_combined_sources,
    build_source_catalogue,
    display_interval_ms,
    parse_arguments,
)


def test_the_default_rate_is_the_ten_hertz_the_timer_used_to_hardcode():
    """The knob replaced a constant, so its default has to be that constant."""
    assert DEFAULT_DISPLAY_RATE_HZ == 10.0
    assert display_interval_ms(DEFAULT_DISPLAY_RATE_HZ) == 100


@pytest.mark.parametrize(
    "rate_hz, expected_ms",
    [(1.0, 1000), (10.0, 100), (30.0, 33), (60.0, 17)],
)
def test_a_rate_becomes_the_matching_timer_interval(rate_hz, expected_ms):
    assert display_interval_ms(rate_hz) == expected_ms


def test_an_absurd_rate_is_clamped_rather_than_refused():
    """A typo in --fps should give a slow or fast picture, not a crash or a
    zero-millisecond timer spinning the main thread."""
    assert display_interval_ms(0.0) == display_interval_ms(MIN_DISPLAY_RATE_HZ)
    assert display_interval_ms(-5.0) == display_interval_ms(MIN_DISPLAY_RATE_HZ)
    assert display_interval_ms(100_000.0) == display_interval_ms(MAX_DISPLAY_RATE_HZ)
    assert display_interval_ms(100_000.0) > 0


def test_the_rate_comes_off_the_command_line():
    arguments, _ = parse_arguments(["main.py", "--fps", "25"])
    assert arguments.fps == 25.0


def test_unknown_options_are_left_for_qt():
    """Qt reads argv too, for platform flags like -style. Swallowing those would
    be a surprising thing for a display-rate option to do."""
    arguments, qt_arguments = parse_arguments(["main.py", "-style", "Fusion", "--fps", "5"])
    assert arguments.fps == 5.0
    assert qt_arguments == ["-style", "Fusion"]


# -- combined sources ----------------------------------------------------------

def test_the_merged_pill_draws_every_registered_feed():
    combined = build_combined_sources({"SYNTHETIC": None, "REPLAY": None})
    assert combined == {"MERGED": ("SYNTHETIC", "REPLAY")}


def test_a_lone_feed_is_offered_no_merged_pill():
    """It would be the same picture under a second name."""
    assert build_combined_sources({"SYNTHETIC": None}) == {}
    assert build_combined_sources({}) == {}


def test_the_shipped_feeds_do_not_share_icao_addresses():
    """The merged view's one assumption. Two aircraft claiming one address
    collapse into a single track whose trail jumps between them."""
    import json

    from main import DEMO_RECORDING_PATH

    catalogue = build_source_catalogue()
    if "REPLAY" not in catalogue:
        pytest.skip("no recording on this machine")

    synthetic = {flight.icao_address for flight in catalogue["SYNTHETIC"]().flights}
    replay = {json.loads(line)["icao"] for line in DEMO_RECORDING_PATH.open() if line.strip()}
    assert synthetic & replay == set()
