from __future__ import annotations

import numpy as np
import pytest

from globe_vis.cameras.flight import (
    MAX_ARC_ALTITUDE_RADII,
    MAX_DURATION_S,
    MIN_DURATION_S,
    CameraFlight,
    duration_for,
    ease,
    slerp,
)

LONDON = np.array([0.6224, -0.0013, 0.7827])
SYDNEY = np.array([-0.7362, 0.4045, -0.5424])


def unit(vector) -> np.ndarray:
    vector = np.array(vector, dtype=float)
    return vector / np.linalg.norm(vector)


# -- interpolation ------------------------------------------------------------

def test_slerp_hits_both_ends():
    start, end = unit(LONDON), unit(SYDNEY)
    assert slerp(start, end, 0.0) == pytest.approx(start)
    assert slerp(start, end, 1.0) == pytest.approx(end)


def test_slerp_stays_on_the_sphere():
    """Lerping the components would cut through the earth and shrink the vector."""
    start, end = unit(LONDON), unit(SYDNEY)
    for fraction in np.linspace(0.0, 1.0, 11):
        assert np.linalg.norm(slerp(start, end, float(fraction))) == pytest.approx(1.0)


def test_slerp_moves_at_a_constant_angular_rate():
    start, end = unit(LONDON), unit(SYDNEY)
    angles = [
        np.arccos(np.clip(np.dot(start, slerp(start, end, float(f))), -1.0, 1.0))
        for f in np.linspace(0.0, 1.0, 6)
    ]
    steps = np.diff(angles)
    # Loose, because arccos loses precision as the dot product nears 1.
    assert steps == pytest.approx([steps[0]] * len(steps), rel=1.0e-6)


def test_slerp_takes_the_short_way_round():
    """Interpolating longitude as a number would cross the whole planet to get
    from 179 East to 179 West."""
    start = unit([np.cos(np.radians(179.0)), np.sin(np.radians(179.0)), 0.0])
    end = unit([np.cos(np.radians(-179.0)), np.sin(np.radians(-179.0)), 0.0])
    midpoint = slerp(start, end, 0.5)
    longitude_deg = np.degrees(np.arctan2(midpoint[1], midpoint[0]))
    assert abs(longitude_deg) == pytest.approx(180.0, abs=1.0e-9)


def test_slerp_of_a_point_with_itself_is_that_point():
    """Zero angle would divide by a zero sine."""
    assert slerp(unit(LONDON), unit(LONDON), 0.5) == pytest.approx(unit(LONDON))


# -- easing and duration ------------------------------------------------------

def test_easing_starts_and_ends_at_rest():
    """A camera that jerks into motion reads as a glitch rather than a move."""
    assert ease(0.0) == pytest.approx(0.0)
    assert ease(1.0) == pytest.approx(1.0)
    assert ease(0.5) == pytest.approx(0.5)

    step = 1.0e-4
    starting_speed = (ease(step) - ease(0.0)) / step
    middle_speed = (ease(0.5 + step) - ease(0.5)) / step
    assert starting_speed < middle_speed * 0.05


def test_easing_clamps_outside_its_interval():
    assert ease(-1.0) == pytest.approx(0.0)
    assert ease(2.0) == pytest.approx(1.0)


def test_duration_grows_with_distance_but_stays_bounded():
    assert duration_for(0.0) == pytest.approx(MIN_DURATION_S)
    assert duration_for(np.pi) == pytest.approx(MAX_DURATION_S)
    # Between the clamps, where the duration actually varies. Below about 0.8 rad
    # every move takes the minimum, which is the point of having one.
    assert duration_for(1.5) > duration_for(1.0) > MIN_DURATION_S


# -- the flight ---------------------------------------------------------------

def flight_between(start, end, now_s: float = 100.0, altitude_radii: float = 0.5):
    return CameraFlight.between(unit(start), altitude_radii, unit(end), now_s)


def test_a_flight_starts_where_the_camera_was_and_ends_on_the_target():
    flight = flight_between(LONDON, SYDNEY)
    at_start, _ = flight.sample(100.0, unit(SYDNEY))
    at_end, _ = flight.sample(100.0 + flight.duration_s, unit(SYDNEY))
    assert at_start == pytest.approx(unit(LONDON))
    assert at_end == pytest.approx(unit(SYDNEY))


def test_a_flight_finishes_after_its_duration():
    flight = flight_between(LONDON, SYDNEY)
    assert not flight.is_finished(100.0 + flight.duration_s * 0.5)
    assert flight.is_finished(100.0 + flight.duration_s)


def test_altitude_returns_to_where_it_started():
    """The user's zoom level is theirs; the flight borrows it and gives it back."""
    flight = flight_between(LONDON, SYDNEY, altitude_radii=0.5)
    _, at_start = flight.sample(100.0, unit(SYDNEY))
    _, at_end = flight.sample(100.0 + flight.duration_s, unit(SYDNEY))
    assert at_start == pytest.approx(0.5)
    assert at_end == pytest.approx(0.5)


def test_a_long_flight_climbs_on_the_way():
    """Sliding sideways across a quarter of the planet at low altitude is a smear
    of ground; arcing out makes it a journey."""
    flight = flight_between(LONDON, SYDNEY, altitude_radii=0.5)
    _, midway = flight.sample(100.0 + flight.duration_s * 0.5, unit(SYDNEY))
    assert midway > 0.5 * 2.0


def test_a_short_hop_stays_flat():
    """Climbing to visit the next aircraft along would be seasickening."""
    nearby = unit(LONDON + np.array([0.01, 0.0, 0.0]))
    flight = flight_between(LONDON, nearby, altitude_radii=0.5)
    _, midway = flight.sample(100.0 + flight.duration_s * 0.5, nearby)
    assert midway == pytest.approx(0.5, rel=0.03)


def test_the_destination_is_read_afresh_every_frame():
    """Aircraft move. Interpolating towards a snapshot lands the camera where the
    aircraft used to be."""
    flight = flight_between(LONDON, SYDNEY)
    moved_on = unit(SYDNEY + np.array([0.0, 0.05, 0.0]))
    at_end, _ = flight.sample(100.0 + flight.duration_s, moved_on)
    assert at_end == pytest.approx(moved_on)


def test_a_flight_to_where_the_camera_already_is_is_harmless():
    flight = flight_between(LONDON, LONDON)
    direction, altitude = flight.sample(100.0 + flight.duration_s * 0.5, unit(LONDON))
    assert direction == pytest.approx(unit(LONDON))
    assert altitude == pytest.approx(0.5)


def test_the_arc_is_capped_so_the_earth_stays_in_frame():
    """Climbing past whole-earth framing only shrinks the planet, which loses the
    sense of travel the arc exists to give."""
    flight = flight_between(LONDON, SYDNEY, altitude_radii=0.5)
    _, peak = flight.sample(100.0 + flight.duration_s * 0.5, unit(SYDNEY))
    assert peak == pytest.approx(MAX_ARC_ALTITUDE_RADII, rel=1.0e-6)


def test_a_camera_already_high_up_flies_straight_across():
    """It can see the destination already; climbing further says nothing."""
    flight = flight_between(LONDON, SYDNEY, altitude_radii=MAX_ARC_ALTITUDE_RADII * 2.0)
    _, midway = flight.sample(100.0 + flight.duration_s * 0.5, unit(SYDNEY))
    assert midway == pytest.approx(MAX_ARC_ALTITUDE_RADII * 2.0)
