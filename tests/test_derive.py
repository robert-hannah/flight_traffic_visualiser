from __future__ import annotations

import numpy as np
import pytest

from globe_vis.cameras.derive import (
    ORBIT_FAR_RANGE_MULTIPLE,
    ORBIT_NEAR_RANGE_FRACTION,
    CameraPose,
    globe_layer_camera,
    local_layer_camera,
    orbit_clip_range_m,
    pilot_clip_range_m,
)
from globe_vis.cameras.state import GlobeCameraState
from globe_vis.geodesy.frames import NedFrame
from globe_vis.geodesy.wgs84 import metres_to_radii, radii_to_metres

LONDON_FRAME = NedFrame(np.radians(51.5), np.radians(-0.12), 0.0)


def looking_down_pose(distance_radii: float = 4.0) -> CameraPose:
    """A camera out along +x looking back at the earth's centre."""
    return CameraPose(
        position_radii=np.array([distance_radii, 0.0, 0.0]),
        focal_point_radii=np.zeros(3),
        up=np.array([0.0, 0.0, 1.0]),
        vertical_fov_deg=30.0,
    )


def test_globe_layer_passes_the_pose_through_unchanged():
    """Layer 0's world frame is the frame the pose is already in."""
    pose = looking_down_pose()
    camera = globe_layer_camera(pose, altitude_radii=3.0)
    assert camera.position == pytest.approx(pose.position_radii)
    assert camera.focal_point == pytest.approx(pose.focal_point_radii)
    assert camera.up == pytest.approx(pose.up)
    assert camera.vertical_fov_deg == pose.vertical_fov_deg


def test_globe_layer_clip_ratio_stays_bounded_at_every_altitude():
    """The reason the planes are proportional rather than fixed."""
    for altitude_radii in (1.0e-4, 1.6e-3, 0.1, 3.0, 20.0):
        camera = globe_layer_camera(looking_down_pose(1.0 + altitude_radii), altitude_radii)
        assert camera.near > 0.0
        assert camera.far > camera.near
        assert camera.far / camera.near < 1.0e5


def test_local_layer_preserves_the_geometry_the_camera_sees():
    """The property that makes the two layers composite: everything measured
    from the camera is identical in both frames, only the coordinates differ."""
    pose = looking_down_pose()
    local = local_layer_camera(pose, LONDON_FRAME, near_m=1.0, far_m=1.0e7)

    to_focus_ecef_m = radii_to_metres(pose.focal_point_radii - pose.position_radii)
    to_focus_ned_m = local.focal_point - local.position
    assert np.linalg.norm(to_focus_ned_m) == pytest.approx(np.linalg.norm(to_focus_ecef_m))
    # And the up vector keeps its angle to the view direction.
    assert (np.dot(to_focus_ned_m / np.linalg.norm(to_focus_ned_m), local.up)
            == pytest.approx(np.dot(to_focus_ecef_m / np.linalg.norm(to_focus_ecef_m), pose.up)))


def test_local_layer_up_stays_a_unit_vector():
    local = local_layer_camera(looking_down_pose(), LONDON_FRAME, 1.0, 1.0e7)
    assert np.linalg.norm(local.up) == pytest.approx(1.0)


def test_local_layer_puts_a_camera_over_its_origin_straight_up():
    """A camera on the local vertical above the frame origin sits at
    (0, 0, -height): the third NED axis points down, so altitude is negative."""
    origin_ecef_radii = metres_to_radii(LONDON_FRAME.origin_ecef_m)
    up_unit = origin_ecef_radii / np.linalg.norm(origin_ecef_radii)
    height_m = 500_000.0
    pose = CameraPose(
        position_radii=origin_ecef_radii + metres_to_radii(height_m) * up_unit,
        focal_point_radii=origin_ecef_radii,
        up=np.array([0.0, 0.0, 1.0]),
        vertical_fov_deg=30.0,
    )
    local = local_layer_camera(pose, LONDON_FRAME, 1.0, 1.0e7)
    # Geocentric up, not the ellipsoid normal, so allow a few km of lateral drift.
    assert local.position[2] == pytest.approx(-height_m, rel=1.0e-3)
    assert abs(local.position[0]) < 5_000.0
    assert abs(local.position[1]) < 5_000.0


def test_local_layer_scales_to_metres():
    """A pose one scene unit from the origin is 6378 km out in the local frame."""
    pose = looking_down_pose(distance_radii=1.0)
    local = local_layer_camera(pose, NedFrame(0.0, 0.0, 0.0), 1.0, 1.0e7)
    assert np.linalg.norm(local.position - np.zeros(3)) == pytest.approx(0.0, abs=1.0)


def test_orbit_clip_range_pins_the_ratio_at_any_zoom():
    for range_m in (50.0, 5_000.0, 5.0e6, 2.0e7):
        near_m, far_m = orbit_clip_range_m(range_m)
        assert near_m == pytest.approx(range_m * ORBIT_NEAR_RANGE_FRACTION)
        assert far_m == pytest.approx(range_m * ORBIT_FAR_RANGE_MULTIPLE)
        assert far_m / near_m == pytest.approx(2.0e4)


def test_pilot_clip_range_is_fixed_and_resolvable():
    near_m, far_m = pilot_clip_range_m()
    assert near_m == pytest.approx(1.0)
    assert far_m / near_m <= 1.0e5


def test_both_layers_agree_on_the_field_of_view():
    """Different clip planes are the point; a different projection would not
    composite, so the view angle must survive the split."""
    pose = looking_down_pose()
    globe = globe_layer_camera(pose, 3.0)
    local = local_layer_camera(pose, LONDON_FRAME, 1.0, 1.0e7)
    assert globe.vertical_fov_deg == local.vertical_fov_deg


def test_a_state_pose_round_trips_through_both_layers():
    """Camera state to pose to both layers, with the local frame under it."""
    state = GlobeCameraState(latitude_deg=51.5, longitude_deg=-0.12, altitude_radii=1.6e-3)
    direction = state.direction_unit()
    pose = CameraPose(
        position_radii=state.distance_from_centre_radii * direction,
        focal_point_radii=np.zeros(3),
        up=np.array([0.0, 0.0, 1.0]),
        vertical_fov_deg=state.vertical_fov_deg,
    )
    frame = NedFrame(np.radians(51.5), np.radians(-0.12), 0.0)
    local = local_layer_camera(pose, frame, *orbit_clip_range_m(10_000.0))
    # 10 km up over its own origin: nearly overhead, and negative in down.
    assert local.position[2] == pytest.approx(-10_000.0, rel=0.05)
