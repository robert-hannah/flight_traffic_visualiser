from __future__ import annotations

import numpy as np
import pytest

from globe_vis.cameras.cockpit import (
    MAX_LOOK_AZIMUTH_DEG,
    MIN_FIELD_OF_VIEW_DEG,
    PilotCameraState,
    cockpit_pose,
)
from globe_vis.cameras.orbit import (
    MAX_ELEVATION_DEG,
    MAX_RANGE_M,
    MIN_RANGE_M,
    ZOOM_STEP_PER_NOTCH,
    ObliqueCameraState,
    orbit_pose,
)
from globe_vis.cameras.state import CameraMode, GlobeCameraState
from globe_vis.geodesy.frames import ned_basis
from globe_vis.geodesy.wgs84 import geodetic_to_ecef_radii, metres_to_radii, radii_to_metres

OVER_LONDON = (np.radians(51.5), np.radians(-0.12))
CRUISE_HEIGHT_M = 10_000.0

WORLD_X = np.array([1.0, 0.0, 0.0])
WORLD_Y = np.array([0.0, 1.0, 0.0])
WORLD_Z = np.array([0.0, 0.0, 1.0])


def aircraft_position_radii() -> np.ndarray:
    return geodetic_to_ecef_radii(*OVER_LONDON, CRUISE_HEIGHT_M)[0]


def local_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """North, east and up at the aircraft."""
    basis = ned_basis(*OVER_LONDON)
    return basis[:, 0], basis[:, 1], -basis[:, 2]


def oblique_pose(state: ObliqueCameraState):
    north, east, up = local_axes()
    return orbit_pose(
        aircraft_position_radii(), north, east, up,
        state.azimuth_deg, state.elevation_deg, state.range_radii, state.vertical_fov_deg,
    )


# -- the orbit camera generalised ---------------------------------------------

def test_the_global_view_is_the_orbit_camera_about_the_earths_centre():
    """Azimuth becomes longitude and elevation becomes latitude. If this drifts,
    there are two orbit implementations again."""
    state = GlobeCameraState(latitude_deg=35.0, longitude_deg=-120.0, altitude_radii=2.0)
    pose = orbit_pose(
        np.zeros(3), WORLD_X, WORLD_Y, WORLD_Z,
        state.longitude_deg, state.latitude_deg,
        state.distance_from_centre_radii, state.vertical_fov_deg,
    )
    assert pose.position_radii == pytest.approx(
        state.distance_from_centre_radii * state.direction_unit()
    )
    assert pose.focal_point_radii == pytest.approx(np.zeros(3))


def test_the_camera_always_looks_at_what_it_orbits():
    for azimuth_deg in (-170.0, 0.0, 95.0):
        for elevation_deg in (-40.0, 0.0, 70.0):
            pose = oblique_pose(ObliqueCameraState(
                azimuth_deg=azimuth_deg, elevation_deg=elevation_deg, range_m=800.0
            ))
            assert pose.focal_point_radii == pytest.approx(aircraft_position_radii())


def test_range_is_the_distance_to_the_aircraft():
    state = ObliqueCameraState(range_m=1_200.0)
    pose = oblique_pose(state)
    separation_m = radii_to_metres(
        np.linalg.norm(pose.position_radii - aircraft_position_radii())
    )
    assert separation_m == pytest.approx(1_200.0, rel=1.0e-9)


def test_zero_azimuth_puts_the_camera_due_north_of_the_aircraft():
    north, east, _ = local_axes()
    pose = oblique_pose(ObliqueCameraState(azimuth_deg=0.0, elevation_deg=0.0, range_m=1_000.0))
    offset = pose.position_radii - aircraft_position_radii()
    assert np.dot(offset, north) > 0.0
    assert np.dot(offset, east) == pytest.approx(0.0, abs=1.0e-12)


def test_ninety_degrees_of_azimuth_puts_it_due_east():
    north, east, _ = local_axes()
    pose = oblique_pose(ObliqueCameraState(azimuth_deg=90.0, elevation_deg=0.0, range_m=1_000.0))
    offset = pose.position_radii - aircraft_position_radii()
    assert np.dot(offset, east) > 0.0
    assert np.dot(offset, north) == pytest.approx(0.0, abs=1.0e-12)


def test_positive_elevation_puts_the_camera_above_the_aircraft():
    _, _, up = local_axes()
    above = oblique_pose(ObliqueCameraState(elevation_deg=30.0, range_m=1_000.0))
    below = oblique_pose(ObliqueCameraState(elevation_deg=-30.0, range_m=1_000.0))
    assert np.dot(above.position_radii - aircraft_position_radii(), up) > 0.0
    assert np.dot(below.position_radii - aircraft_position_radii(), up) < 0.0


def test_elevation_is_measured_from_the_local_horizontal():
    _, _, up = local_axes()
    pose = oblique_pose(ObliqueCameraState(elevation_deg=25.0, range_m=1_000.0))
    offset = pose.position_radii - aircraft_position_radii()
    elevation_deg = np.degrees(np.arcsin(np.dot(offset, up) / np.linalg.norm(offset)))
    assert elevation_deg == pytest.approx(25.0)


def test_the_horizon_never_tilts_however_you_orbit():
    """Up is rederived from local vertical every time, never integrated."""
    north, east, up = local_axes()
    for azimuth_deg in np.linspace(-180.0, 180.0, 13):
        pose = oblique_pose(ObliqueCameraState(azimuth_deg=float(azimuth_deg), elevation_deg=20.0))
        view_direction = pose.focal_point_radii - pose.position_radii
        # Up stays in the plane of local vertical and the view direction, so it
        # has no component along the horizontal perpendicular to the view.
        sideways = np.cross(view_direction, up)
        sideways /= np.linalg.norm(sideways)
        assert np.dot(pose.up, sideways) == pytest.approx(0.0, abs=1.0e-12)


def test_orbit_zoom_moves_closer_geometrically():
    state = ObliqueCameraState(range_m=1_000.0)
    state.zoom_by_notches(1.0)
    assert state.range_m == pytest.approx(1_000.0 / ZOOM_STEP_PER_NOTCH)
    state.zoom_by_notches(-1.0)
    assert state.range_m == pytest.approx(1_000.0)


def test_orbit_state_clamps_its_pose():
    state = ObliqueCameraState(azimuth_deg=540.0, elevation_deg=200.0, range_m=1.0e9)
    state.clamp()
    assert state.azimuth_deg == pytest.approx(-180.0)
    assert state.elevation_deg == pytest.approx(MAX_ELEVATION_DEG)
    assert state.range_m == pytest.approx(MAX_RANGE_M)

    close = ObliqueCameraState(range_m=0.1)
    close.clamp()
    assert close.range_m == pytest.approx(MIN_RANGE_M)


# -- the cockpit --------------------------------------------------------------

def pilot_pose(state: PilotCameraState, heading_rad=0.0, pitch_rad=0.0, roll_rad=0.0):
    return cockpit_pose(
        aircraft_position_radii(), ned_basis(*OVER_LONDON),
        heading_rad, pitch_rad, roll_rad, state,
    )


def test_the_pilot_sits_forward_and_above_the_aircraft_origin():
    """On the flight deck, not on the centre of gravity - and not inside the nose
    cone, which is what sitting exactly at the origin looks like."""
    north, east, up = local_axes()
    state = PilotCameraState()
    pose = pilot_pose(state, heading_rad=0.0)

    offset_m = radii_to_metres(pose.position_radii - aircraft_position_radii())
    forward_m, up_m = state.eye_offset_body_m[0], -state.eye_offset_body_m[2]
    assert np.dot(offset_m, north) == pytest.approx(forward_m, rel=1.0e-6)
    assert np.dot(offset_m, up) == pytest.approx(up_m, rel=1.0e-6)
    assert np.dot(offset_m, east) == pytest.approx(0.0, abs=1.0e-6)


def test_the_eye_offset_rides_the_airframe():
    """Heading east puts the flight deck east of the centre of gravity."""
    north, east, _ = local_axes()
    pose = pilot_pose(PilotCameraState(), heading_rad=np.radians(90.0))
    offset_m = radii_to_metres(pose.position_radii - aircraft_position_radii())
    assert np.dot(offset_m, east) > 10.0
    assert np.dot(offset_m, north) == pytest.approx(0.0, abs=1.0e-6)


def test_looking_around_does_not_move_the_eye():
    """The head turns; it does not slide up the fuselage."""
    straight_ahead = pilot_pose(PilotCameraState())
    over_a_shoulder = pilot_pose(PilotCameraState(look_azimuth_deg=120.0))
    assert over_a_shoulder.position_radii == pytest.approx(straight_ahead.position_radii)


def test_looking_straight_ahead_looks_along_the_track():
    north, east, up = local_axes()
    pose = pilot_pose(PilotCameraState(), heading_rad=np.radians(90.0))
    view_direction = pose.focal_point_radii - pose.position_radii
    view_direction /= np.linalg.norm(view_direction)

    assert np.dot(view_direction, east) == pytest.approx(1.0, abs=1.0e-9)
    assert np.dot(view_direction, up) == pytest.approx(0.0, abs=1.0e-9)


def test_level_flight_keeps_the_pilots_head_up():
    _, _, up = local_axes()
    pose = pilot_pose(PilotCameraState(), heading_rad=np.radians(210.0))
    assert np.dot(pose.up, up) == pytest.approx(1.0, abs=1.0e-9)


def test_a_climb_lifts_the_view_above_the_horizon():
    _, _, up = local_axes()
    pose = pilot_pose(PilotCameraState(), pitch_rad=np.radians(10.0))
    view_direction = pose.focal_point_radii - pose.position_radii
    view_direction /= np.linalg.norm(view_direction)
    assert np.dot(view_direction, up) == pytest.approx(np.sin(np.radians(10.0)), abs=1.0e-9)


def test_the_horizon_tips_with_the_aircraft_in_a_bank():
    """Deliberate: a pilot's head does not roll relative to the airframe."""
    north, _, up = local_axes()
    pose = pilot_pose(PilotCameraState(), heading_rad=0.0, roll_rad=np.radians(30.0))
    # Banked right, so the pilot's up tilts towards the right wing - eastward.
    assert np.dot(pose.up, up) == pytest.approx(np.cos(np.radians(30.0)), abs=1.0e-9)


def test_looking_right_turns_the_view_without_moving_the_aircraft():
    north, east, _ = local_axes()
    pose = pilot_pose(PilotCameraState(look_azimuth_deg=90.0), heading_rad=0.0)
    view_direction = pose.focal_point_radii - pose.position_radii
    view_direction /= np.linalg.norm(view_direction)

    assert np.dot(view_direction, east) == pytest.approx(1.0, abs=1.0e-9)
    # The eye stays on the flight deck; only the view direction turned.
    assert pose.position_radii == pytest.approx(pilot_pose(PilotCameraState()).position_radii)


def test_the_look_offset_rides_the_airframe():
    """Look left and it stays left through a turn - the reason the offset is held
    in body axes rather than as a world direction."""
    north, east, _ = local_axes()
    looking_left = PilotCameraState(look_azimuth_deg=-90.0)

    heading_north = pilot_pose(looking_left, heading_rad=0.0)
    heading_east = pilot_pose(looking_left, heading_rad=np.radians(90.0))

    def direction(pose):
        view = pose.focal_point_radii - pose.position_radii
        return view / np.linalg.norm(view)

    # Looking left of north is west; looking left of east is north.
    assert np.dot(direction(heading_north), east) == pytest.approx(-1.0, abs=1.0e-9)
    assert np.dot(direction(heading_east), north) == pytest.approx(1.0, abs=1.0e-9)


def test_pilot_zoom_narrows_the_field_of_view():
    state = PilotCameraState()
    wide = state.vertical_fov_deg
    state.zoom_by_notches(2.0)
    assert state.vertical_fov_deg < wide
    state.zoom_by_notches(-20.0)
    assert state.vertical_fov_deg <= 90.0


def test_pilot_state_clamps_its_look_and_zoom():
    state = PilotCameraState(look_azimuth_deg=300.0, look_elevation_deg=-200.0,
                             vertical_fov_deg=1.0)
    state.clamp()
    assert state.look_azimuth_deg == pytest.approx(MAX_LOOK_AZIMUTH_DEG)
    assert state.look_elevation_deg == pytest.approx(-80.0)
    assert state.vertical_fov_deg == pytest.approx(MIN_FIELD_OF_VIEW_DEG)


def test_only_the_global_view_works_without_an_aircraft():
    assert CameraMode.GLOBAL.needs_focus is False
    assert CameraMode.OBLIQUE.needs_focus is True
    assert CameraMode.PILOT.needs_focus is True
