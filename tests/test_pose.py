from __future__ import annotations

import numpy as np
import pytest

from globe_vis.data.pose import (
    MAX_BANK_ANGLE_RAD,
    STANDARD_GRAVITY_MPS2,
    pose_from_track,
    wrap_to_pi,
)
from globe_vis.data.track import TrackPoint


# Timestamps are epoch milliseconds, so a one-second gap between reports - the
# ADS-B rate these estimates are tuned for - is a thousand of them.
ONE_SECOND_MS = 1000


def cruise_point(time_ms: int, ground_track_deg: float = 90.0, **overrides) -> TrackPoint:
    """A level cruise report at 10 km and 230 m/s, with fields overridable."""
    fields = dict(
        time_ms=time_ms,
        latitude_deg=51.5,
        longitude_deg=-0.12,
        altitude_m=10_000.0,
        ground_track_deg=ground_track_deg,
        ground_speed_mps=230.0,
        vertical_rate_mps=0.0,
    )
    fields.update(overrides)
    return TrackPoint(**fields)


def test_level_flight_is_wings_level_and_nose_level():
    pose = pose_from_track(cruise_point(0), cruise_point(ONE_SECOND_MS))
    assert pose.heading_rad == pytest.approx(np.radians(90.0))
    assert pose.pitch_rad == pytest.approx(0.0)
    assert pose.roll_rad == pytest.approx(0.0)


def test_first_report_has_no_roll_because_turn_rate_needs_two_samples():
    pose = pose_from_track(None, cruise_point(0, ground_track_deg=270.0))
    assert pose.roll_rad == pytest.approx(0.0)
    assert pose.heading_rad == pytest.approx(np.radians(270.0))


def test_climb_pitches_the_nose_up():
    climbing = cruise_point(ONE_SECOND_MS, vertical_rate_mps=12.0)
    pose = pose_from_track(cruise_point(0), climbing)
    assert pose.pitch_rad == pytest.approx(np.arcsin(12.0 / 230.0))
    assert pose.pitch_rad > 0.0


def test_descent_pitches_the_nose_down():
    pose = pose_from_track(cruise_point(0), cruise_point(ONE_SECOND_MS, vertical_rate_mps=-12.0))
    assert pose.pitch_rad < 0.0


def test_turn_banks_by_the_coordinated_turn_relation():
    turn_rate_deg_s = 1.0
    pose = pose_from_track(cruise_point(0, 90.0), cruise_point(ONE_SECOND_MS, 90.0 + turn_rate_deg_s))
    expected_roll_rad = np.arctan(np.radians(turn_rate_deg_s) * 230.0 / STANDARD_GRAVITY_MPS2)
    assert pose.roll_rad == pytest.approx(expected_roll_rad)


def test_left_turn_banks_left():
    pose = pose_from_track(cruise_point(0, 90.0), cruise_point(ONE_SECOND_MS, 89.0))
    assert pose.roll_rad < 0.0


def test_bank_is_clamped_against_noisy_track_reports():
    """A one-second 20 degree track jump implies an impossible bank; clamp it."""
    pose = pose_from_track(cruise_point(0, 0.0), cruise_point(ONE_SECOND_MS, 20.0))
    assert pose.roll_rad == pytest.approx(MAX_BANK_ANGLE_RAD)


def test_turn_through_north_does_not_produce_a_reversal():
    pose = pose_from_track(cruise_point(0, 359.0), cruise_point(ONE_SECOND_MS, 1.0))
    assert pose.roll_rad > 0.0


def test_stationary_aircraft_has_no_attitude():
    parked = cruise_point(ONE_SECOND_MS, ground_speed_mps=0.0, vertical_rate_mps=0.0)
    pose = pose_from_track(cruise_point(0), parked)
    assert pose.pitch_rad == pytest.approx(0.0)
    assert pose.roll_rad == pytest.approx(0.0)


def test_repeated_reports_at_the_same_timestamp_do_not_divide_by_zero():
    pose = pose_from_track(cruise_point(5 * ONE_SECOND_MS, 90.0), cruise_point(5 * ONE_SECOND_MS, 95.0))
    assert pose.roll_rad == pytest.approx(0.0)


@pytest.mark.parametrize(
    "angle_rad, expected_rad",
    [
        (0.0, 0.0),
        (np.radians(179.0), np.radians(179.0)),
        # The interval is half-open at +pi, so a half turn lands on -pi.
        (np.pi, -np.pi),
        (3.0 * np.pi, -np.pi),
        (2.5 * np.pi, np.pi / 2),
        (-2.5 * np.pi, -np.pi / 2),
    ],
)
def test_wrap_to_pi(angle_rad, expected_rad):
    assert wrap_to_pi(angle_rad) == pytest.approx(expected_rad)
