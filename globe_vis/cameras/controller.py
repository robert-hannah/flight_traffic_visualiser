from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pyvista as pv

from globe_vis.cameras.derive import (
    CameraPose,
    ViewGeometry,
    globe_layer_camera,
    local_layer_camera,
    orbit_clip_range_m,
)
from globe_vis.cameras.cockpit import PilotCameraState, cockpit_pose
from globe_vis.cameras.derive import pilot_clip_range_m
from globe_vis.cameras.flight import CameraFlight
from globe_vis.cameras.orbit import ObliqueCameraState, orbit_pose
from globe_vis.cameras.state import CameraMode, GlobeCameraState
from globe_vis.geodesy.frames import GeodeticPlacement, ned_basis
from globe_vis.geodesy.wgs84 import (
    WGS84_SEMI_MAJOR_AXIS_M,
    geocentric_surface_radius_radii,
    geodetic_to_ecef_m,
    geodetic_to_geocentric_latitude_rad,
    metres_to_radii,
    radii_to_metres,
)
from globe_vis.scene.layers import RenderLayers, write_camera
from globe_vis.scene.world import GlobalScene

# Floor on cos(latitude) when converting horizontal drag to longitude. Without it
# the 1/cos term runs away near the poles and a small drag spins the globe.
MIN_LATITUDE_COSINE = 0.20

# Orbit sensitivity: a drag across a 1400 px window swings the camera most of the
# way around the aircraft. Fixed rather than derived from range, because an orbit
# is an angle - it does not get bigger when you back off.
ORBIT_DEGREES_PER_PIXEL = 0.25

# How far the cursor may travel between press and release and still count as a
# click. Four pixels absorbs the wobble in a real click without swallowing a
# deliberate nudge of the camera.
CLICK_TRAVEL_LIMIT_PX = 4.0


class GlobeCameraController:
    """Constrained maps-style orbit interaction for the global view.

    Construct once after the meshes are added. It outranks the interactor style
    and consumes mouse events, so PyVista camera helpers (`enable_trackball_style`,
    `view_isometric`) must not be called afterwards - they will fight it.
    """

    def __init__(
        self,
        plotter: pv.Plotter,
        scene: GlobalScene | None = None,
        state: GlobeCameraState | None = None,
        layers: RenderLayers | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.plotter = plotter
        self.clock = clock
        self.scene = scene
        self.layers = layers
        self.state = state or GlobeCameraState()

        # One state object per mode, all live at once, so switching views and
        # switching back returns to where you left off rather than resetting.
        self.mode = CameraMode.GLOBAL
        self.oblique = ObliqueCameraState()
        self.pilot = PilotCameraState()
        # Pushed in by the command layer on focus change and on every report for
        # the focused aircraft. None means no aircraft to attach to.
        self.focus_placement: GeodeticPlacement | None = None
        # Whether the global view re-centres on the focus as it moves. Dragging
        # lets go, because a camera that snaps back on the next report is a
        # camera you cannot look away with.
        self.follow_focus = False
        # A move in progress towards a newly focused aircraft, or None.
        self.flight: CameraFlight | None = None

        # Set only by button press and release, so a dropped release event
        # degrades to "dragging stops working" rather than "the globe follows the
        # cursor forever".
        self._is_dragging = False
        self._drag_anchor_px = (0, 0)
        self._press_origin_px = (0, 0)

        # Called with display pixels when a press and release land in the same
        # place. The controller does not know what a click means - selection is
        # the command layer's business.
        self.on_click: Callable[[int, int], None] | None = None

        # Called after every pose change so readouts can follow the camera
        # without the UI reaching in here. Takes the derived pose rather than any
        # mode's state, so a listener works in every view and cannot drive the
        # camera from a notification.
        self.on_pose_changed: Callable[[CameraPose], None] | None = None

        self._take_exclusive_control()
        self.apply_to_camera()

    def _take_exclusive_control(self) -> None:
        """Register mouse observers that outrank the active interactor style.

        WHY NOT SetInteractorStyle
            PyVista re-installs its own style during show(), which orphans any
            style set beforehand along with every observer hanging off it. Styles
            register their observers at priority 0.0, so an observer above that
            runs first, and setting the command's abort flag stops the event
            reaching the style at all. This survives PyVista swapping styles at
            any point.
        """
        interactor = self.plotter.iren.interactor
        self._observer_ids: dict[str, int] = {}
        handlers = {
            "LeftButtonPressEvent": self._on_button_press,
            "LeftButtonReleaseEvent": self._on_button_release,
            "MouseMoveEvent": self._on_mouse_move,
            "MouseWheelForwardEvent": self._on_wheel_forward,
            "MouseWheelBackwardEvent": self._on_wheel_backward,
        }
        for event_name, handler in handlers.items():
            # Any priority above 0.0 beats the style.
            self._observer_ids[event_name] = interactor.AddObserver(event_name, handler, 10.0)

    def _abort(self, interactor, event_name: str) -> None:
        """Stop an event reaching the interactor style below.

        Without this the trackball style also processes the drag, tumbling the
        camera freely and accumulating the roll that the state class exists to
        make impossible.
        """
        command = interactor.GetCommand(self._observer_ids[event_name])
        if command is not None:
            command.SetAbortFlag(1)

    def _on_button_press(self, caller, _event) -> None:
        self._is_dragging = True
        self._drag_anchor_px = caller.GetEventPosition()
        self._press_origin_px = self._drag_anchor_px
        self._abort(caller, "LeftButtonPressEvent")

    def _on_button_release(self, caller, _event) -> None:
        self._is_dragging = False
        self._abort(caller, "LeftButtonReleaseEvent")

        # A press and release that never travelled is a click, not a very short
        # drag. Without the threshold, the hand-wobble in every real click would
        # both nudge the camera and swallow the selection.
        release_px = caller.GetEventPosition()
        travel_px = np.hypot(
            release_px[0] - self._press_origin_px[0], release_px[1] - self._press_origin_px[1]
        )
        if self.on_click is not None and travel_px <= CLICK_TRAVEL_LIMIT_PX:
            self.on_click(release_px[0], release_px[1])

    def _on_mouse_move(self, caller, _event) -> None:
        # Aborted whether or not a drag is in progress, so this controller owns
        # the event unconditionally.
        self._abort(caller, "MouseMoveEvent")
        if not self._is_dragging:
            return

        current_x_px, current_y_px = caller.GetEventPosition()
        delta_x_px = current_x_px - self._drag_anchor_px[0]
        delta_y_px = current_y_px - self._drag_anchor_px[1]
        self._drag_anchor_px = (current_x_px, current_y_px)

        if self.mode is CameraMode.OBLIQUE:
            self._drag_oblique(delta_x_px, delta_y_px)
            return
        if self.mode is CameraMode.PILOT:
            self._drag_pilot(delta_x_px, delta_y_px)
            return
        self._drag_global(delta_x_px, delta_y_px)

    def _drag_global(self, delta_x_px: int, delta_y_px: int) -> None:
        """Drag the ground under the cursor: rotation far out, panning close in.

        Dragging releases the follow lock. Zooming deliberately does not - zooming
        in on a tracked aircraft is the whole point of tracking it.
        """
        self.follow_focus = False
        self.cancel_flight()
        _, viewport_height_px = self.plotter.window_size
        # Arc per pixel from the visible cap: rotation when far out, panning when
        # close in, from one code path.
        degrees_per_pixel = (
            np.degrees(self.state.half_visible_arc_rad()) / (viewport_height_px * 0.5)
        )
        # Meridians converge, so a pixel of horizontal drag is more longitude the
        # further from the equator the camera sits.
        latitude_cosine = max(np.cos(np.radians(self.state.latitude_deg)), MIN_LATITUDE_COSINE)

        self.state.longitude_deg -= delta_x_px * degrees_per_pixel / latitude_cosine
        self.state.latitude_deg -= delta_y_px * degrees_per_pixel
        self.state.clamp()
        self.apply_to_camera()

    def _drag_oblique(self, delta_x_px: int, delta_y_px: int) -> None:
        """Swing the camera around the aircraft, dragging it with the cursor."""
        self.oblique.azimuth_deg += delta_x_px * ORBIT_DEGREES_PER_PIXEL
        self.oblique.elevation_deg -= delta_y_px * ORBIT_DEGREES_PER_PIXEL
        self.oblique.clamp()
        self.apply_to_camera()

    def _drag_pilot(self, delta_x_px: int, delta_y_px: int) -> None:
        """Turn the pilot's head. Drag left and the view swings right, as if
        pulling the outside world across the windscreen."""
        self.pilot.look_azimuth_deg -= delta_x_px * self._look_degrees_per_pixel()
        self.pilot.look_elevation_deg += delta_y_px * self._look_degrees_per_pixel()
        self.pilot.clamp()
        self.apply_to_camera()

    def _look_degrees_per_pixel(self) -> float:
        """Look sensitivity, scaled by field of view so a zoomed-in view pans
        proportionally slower rather than flinging the horizon around."""
        _, viewport_height_px = self.plotter.window_size
        return self.pilot.vertical_fov_deg / max(viewport_height_px, 1)

    def _on_wheel_forward(self, caller, _event) -> None:
        self._abort(caller, "MouseWheelForwardEvent")
        self.zoom_by_notches(1.0)

    def _on_wheel_backward(self, caller, _event) -> None:
        self._abort(caller, "MouseWheelBackwardEvent")
        self.zoom_by_notches(-1.0)

    def zoom_by_notches(self, notches: float) -> None:
        """Zoom by a possibly fractional number of wheel notches; positive is in.

        What zoom means depends on the mode: altitude globally, orbit range in
        the oblique view, field of view from the cockpit - where moving the
        camera would mean moving the aircraft.

        Public because VTK's wheel events are whole notches only: under Qt the
        shell intercepts the wheel itself to preserve the fractional delta, and
        calls this instead.
        """
        if self.mode is CameraMode.OBLIQUE:
            self.oblique.zoom_by_notches(notches)
        elif self.mode is CameraMode.PILOT:
            self.pilot.zoom_by_notches(notches)
        else:
            # Reaching for the wheel means taking over, and the flight owns
            # altitude while it runs - leaving it going would undo the zoom.
            self.cancel_flight()
            self.state.zoom_by_notches(notches)
        self.apply_to_camera()

    def set_mode(self, mode: CameraMode) -> None:
        """Switch view. Each mode keeps its own pose, so switching back returns
        to where it was left."""
        # A flight belongs to the global view; leaving it abandons the journey.
        self.cancel_flight()
        self.mode = mode
        self.apply_to_camera()

    def set_focus_placement(self, placement: GeodeticPlacement | None) -> None:
        """Point the attached modes at an aircraft, or at nothing.

        In the global view this is also what makes the camera track: the pose
        arrives on every report, so following is just re-centring on each one.
        """
        self.focus_placement = placement
        if self.mode.needs_focus:
            self.apply_to_camera()
        elif self.follow_focus and placement is not None and not self.is_flying:
            # Mid-flight the interpolation owns the camera; snapping to each
            # report would cancel out the animation it is running.
            self.centre_on(placement)

    def _direction_to(self, placement: GeodeticPlacement) -> np.ndarray:
        """Unit vector from the earth's centre towards a geodetic position."""
        position_ecef_m = geodetic_to_ecef_m(
            placement.latitude_rad, placement.longitude_rad, placement.height_m
        )[0]
        return position_ecef_m / np.linalg.norm(position_ecef_m)

    def start_flight_to(self, placement: GeodeticPlacement) -> None:
        """Begin flying the global camera to an aircraft rather than jumping.

        Only the global view flies: the attached views are already on the
        aircraft the moment the focus changes, so there is nothing to travel.
        """
        if self.mode is not CameraMode.GLOBAL:
            return
        self.flight = CameraFlight.between(
            start_direction_unit=self.state.direction_unit(),
            start_altitude_radii=self.state.altitude_radii,
            target_direction_unit=self._direction_to(placement),
            now_s=self.clock(),
        )

    def advance_flight(self) -> bool:
        """Step an in-progress flight. Returns whether one is still running.

        Driven by a timer on the main thread. The destination is re-read here on
        every frame, so the camera converges on where the aircraft is now rather
        than where it was when the flight was planned.
        """
        if self.flight is None:
            return False
        if self.focus_placement is None:
            self.cancel_flight()
            return False

        now_s = self.clock()
        direction_unit, altitude_radii = self.flight.sample(
            now_s, self._direction_to(self.focus_placement)
        )
        self.state.set_direction(direction_unit)
        self.state.altitude_radii = altitude_radii
        self.state.clamp()

        if self.flight.is_finished(now_s):
            self.flight = None
        self.apply_to_camera()
        return self.flight is not None

    def cancel_flight(self) -> None:
        """Drop any flight in progress, leaving the camera where it got to."""
        self.flight = None

    @property
    def is_flying(self) -> bool:
        """Whether the camera is mid-flight to somewhere."""
        return self.flight is not None

    def centre_on(self, placement: GeodeticPlacement) -> None:
        """Put a geodetic position at screen centre, keeping the current altitude.

        Latitude is converted because the state holds the geocentric direction
        angle - skipping it would leave the aircraft about 21 km off centre at
        mid latitudes, which at close zoom is off screen entirely.
        """
        self.state.latitude_deg = float(np.degrees(
            geodetic_to_geocentric_latitude_rad(placement.latitude_rad)
        ))
        self.state.longitude_deg = float(np.degrees(placement.longitude_rad))
        self.state.clamp()
        self.apply_to_camera()

    # -- pose, one function per mode -----------------------------------------

    def current_pose(self) -> CameraPose:
        """The pose the active mode describes, in ECEF scene units.

        Falls back to the global view whenever a mode that needs an aircraft has
        not got one, so a track going stale mid-flight degrades to a picture
        rather than to an exception.
        """
        if self.mode is CameraMode.GLOBAL or self.focus_placement is None:
            return self._global_pose()
        if self.mode is CameraMode.OBLIQUE:
            return self._oblique_pose(self.focus_placement)
        return self._pilot_pose(self.focus_placement)

    def _global_pose(self) -> CameraPose:
        """Orbit the earth's centre. The degenerate case of the orbit camera:
        azimuth is longitude, elevation is latitude, up is the spin axis."""
        return orbit_pose(
            centre_radii=np.zeros(3),
            forward_axis=np.array([1.0, 0.0, 0.0]),
            right_axis=np.array([0.0, 1.0, 0.0]),
            up_axis=np.array([0.0, 0.0, 1.0]),
            azimuth_deg=self.state.longitude_deg,
            elevation_deg=self.state.latitude_deg,
            range_radii=self.state.distance_from_centre_radii,
            vertical_fov_deg=self.state.vertical_fov_deg,
        )

    def _oblique_pose(self, placement: GeodeticPlacement) -> CameraPose:
        """Orbit the focus aircraft, in its own local frame."""
        basis = ned_basis(placement.latitude_rad, placement.longitude_rad)
        north, east, down = basis[:, 0], basis[:, 1], basis[:, 2]
        centre_radii = metres_to_radii(geodetic_to_ecef_m(
            placement.latitude_rad, placement.longitude_rad, placement.height_m
        )[0])
        return orbit_pose(
            centre_radii=centre_radii,
            forward_axis=north,
            right_axis=east,
            up_axis=-down,
            azimuth_deg=self.oblique.azimuth_deg,
            elevation_deg=self.oblique.elevation_deg,
            range_radii=self.oblique.range_radii,
            vertical_fov_deg=self.oblique.vertical_fov_deg,
        )

    def _pilot_pose(self, placement: GeodeticPlacement) -> CameraPose:
        """Look out of the focus aircraft's cockpit."""
        position_radii = metres_to_radii(geodetic_to_ecef_m(
            placement.latitude_rad, placement.longitude_rad, placement.height_m
        )[0])
        return cockpit_pose(
            position_radii=position_radii,
            ned_basis_at_aircraft=ned_basis(placement.latitude_rad, placement.longitude_rad),
            heading_rad=placement.heading_rad,
            pitch_rad=placement.pitch_rad,
            roll_rad=placement.roll_rad,
            state=self.pilot,
        )

    def _local_clip_range_m(self, pose: CameraPose) -> tuple[float, float]:
        """Near and far for the local layer, chosen by what the mode is doing.

        Oblique scales with orbit range so the ratio is pinned however far out
        you pull; the cockpit is fixed, because the nearest thing is always a
        wingtip. Globally there is nothing on the local layer worth resolving, so
        the camera's distance from the frame origin is the only sensible driver.
        """
        if self.mode is CameraMode.OBLIQUE and self.focus_placement is not None:
            return orbit_clip_range_m(self.oblique.range_m)
        if self.mode is CameraMode.PILOT and self.focus_placement is not None:
            return pilot_clip_range_m()
        distance_to_origin_m = float(np.linalg.norm(
            radii_to_metres(pose.position_radii) - self.layers.ned_frame.origin_ecef_m
        ))
        return orbit_clip_range_m(distance_to_origin_m)

    def apply_to_camera(self) -> None:
        """Write the pose to every layer's camera. The single point where the
        vtkCameras are written, which is what keeps the layers in agreement."""
        pose = self.current_pose()

        # Derived from the pose rather than from the global state, because in the
        # oblique and pilot views the camera is wherever the aircraft put it.
        distance_from_centre_radii = float(np.linalg.norm(pose.position_radii))
        geocentric_latitude_rad = float(np.arcsin(np.clip(
            pose.position_radii[2] / distance_from_centre_radii, -1.0, 1.0
        )))
        surface_radius_radii = float(geocentric_surface_radius_radii(geocentric_latitude_rad))
        altitude_radii = max(distance_from_centre_radii - surface_radius_radii, 0.0)

        globe_camera = globe_layer_camera(pose, altitude_radii, surface_radius_radii)
        # VTK re-clamps a near plane it considers too close unless told otherwise.
        self.plotter.renderer.SetNearClippingPlaneTolerance(1.0e-6)

        if self.layers is None:
            write_camera(self.plotter.renderer.GetActiveCamera(), globe_camera)
        else:
            near_m, far_m = self._local_clip_range_m(pose)
            self.layers.apply_cameras(
                globe_camera, local_layer_camera(pose, self.layers.ned_frame, near_m, far_m)
            )

        # Everything whose appearance depends on where the camera is - the limb
        # fade, symbol size, and hiding what the earth's bulge has swallowed.
        if self.scene is not None:
            _, viewport_height_px = self.plotter.window_size
            self.scene.update_for_camera(ViewGeometry.from_pose(
                pose, distance_from_centre_radii, surface_radius_radii, viewport_height_px,
            ))

        if self.on_pose_changed is not None:
            self.on_pose_changed(pose)

        if self.plotter.render_window is not None:
            self.plotter.render()

    def fly_to(self, latitude_deg: float, longitude_deg: float, altitude_km: float) -> None:
        """Jump the camera over a geographic location. No interpolation yet.

        Latitude is GEODETIC, as printed on a chart, while the state stores the
        geocentric direction angle - so it is converted here. Skipping this puts
        the requested point about 21 km off screen centre at mid latitudes.
        """
        self.state.latitude_deg = float(np.degrees(
            geodetic_to_geocentric_latitude_rad(np.radians(latitude_deg))
        ))
        self.state.longitude_deg = longitude_deg
        self.state.altitude_radii = altitude_km * 1000.0 / WGS84_SEMI_MAJOR_AXIS_M
        self.state.clamp()
        self.apply_to_camera()
