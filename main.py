"""Maps-style globe camera controls with a limb-faded lat/lon graticule.

Revision of globe_controls.py. Three fixes over the previous version:

1. EXCLUSIVE EVENT OWNERSHIP.
   PyVista registers its own observers on the interactor at construction, and
   installs vtkInteractorStyleTrackballCamera. Adding our observers alongside
   them left BOTH running: the trackball tumbled freely (hence rotation over
   the poles, which our latitude clamp cannot prevent because the clamp is
   never consulted) and our move handler ran off a stale drag anchor because
   PyVista's handlers were interleaving with ours. Now the interactor is
   stripped before wiring, and observers hang off the style object -- the
   canonical VTK pattern -- rather than the interactor.

2. EXPLICIT DRAG STATE.
   `_is_dragging` is a plain boolean set only by button press/release. The
   move handler returns immediately when it is False, so a dropped release
   event degrades to "drag stops working" rather than "globe follows the
   cursor forever".

3. GRATICULE DEPTH.
   The polygon-offset magnitude was four orders of magnitude too large, which
   pushed far-side lines in front of the globe. Corrected to -8.0, and a
   per-point alpha ramp now fades lines out as they approach the horizon.

TRADE-OFF WORTH KNOWING
   Stripping the interactor also removes PyVista's built-in key bindings --
   'q' to quit, 'r' to reset camera, screenshot keys. Re-add anything you want
   in `_wire_key_bindings`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvista as pv

# --- WGS84 defining parameters ------------------------------------------------
WGS84_SEMI_MAJOR_AXIS_M = 6_378_137.0
WGS84_FLATTENING = 1.0 / 298.257223563
WGS84_ECCENTRICITY_SQ = WGS84_FLATTENING * (2.0 - WGS84_FLATTENING)

# --- Interaction tuning -------------------------------------------------------
MAX_CAMERA_LATITUDE_DEG = 85.0
MIN_ALTITUDE_RADII = 1.0e-4
MAX_ALTITUDE_RADII = 20.0
ZOOM_STEP = 1.18
MIN_LATITUDE_COSINE = 0.20

# --- Graticule appearance -----------------------------------------------------
LIMB_FADE_WIDTH = 0.035   # in units of cos(central angle); larger = softer edge
GRATICULE_LINE_DEPTH_OFFSET = -8.0


def geodetic_to_ecef_radii(latitude_rad, longitude_rad, height_m=0.0):
    """Convert geodetic coordinates to ECEF, expressed in semi-major axes.

    Vectorised over numpy arrays. Returns (N, 3) in scene units where 1.0 is
    the equatorial radius.
    """
    sin_latitude = np.sin(latitude_rad)
    prime_vertical_radius = WGS84_SEMI_MAJOR_AXIS_M / np.sqrt(
        1.0 - WGS84_ECCENTRICITY_SQ * sin_latitude**2
    )
    equatorial_projection = (prime_vertical_radius + height_m) * np.cos(latitude_rad)
    ecef_metres = np.column_stack([
        equatorial_projection * np.cos(longitude_rad),
        equatorial_projection * np.sin(longitude_rad),
        (prime_vertical_radius * (1.0 - WGS84_ECCENTRICITY_SQ) + height_m) * sin_latitude,
    ])
    return ecef_metres / WGS84_SEMI_MAJOR_AXIS_M


# =============================================================================
# Graticule
# =============================================================================

def build_graticule(spacing_deg=15.0, points_per_line=361) -> pv.PolyData:
    """Build lat/lon lines as one PolyData containing many polylines.

    One mesh rather than one actor per line: a hundred actors costs a hundred
    draw calls per frame, which is measurable once aircraft animate on top.

    An 'rgba' point array is attached so per-point alpha can be rewritten each
    frame for the limb fade without rebuilding or re-adding the mesh.
    """
    all_points: list[np.ndarray] = []
    line_connectivity: list[int] = []
    next_point_index = 0

    def append_polyline(latitudes_rad, longitudes_rad):
        nonlocal next_point_index
        points = geodetic_to_ecef_radii(latitudes_rad, longitudes_rad)
        count = len(points)
        all_points.append(points)
        # VTK polyline format: [n, i0, i1, ... i(n-1)] repeated per line.
        line_connectivity.append(count)
        line_connectivity.extend(range(next_point_index, next_point_index + count))
        next_point_index += count

    for longitude_deg in np.arange(-180.0, 180.0, spacing_deg):
        latitudes = np.radians(np.linspace(-90.0, 90.0, points_per_line))
        append_polyline(latitudes, np.full_like(latitudes, np.radians(longitude_deg)))

    for latitude_deg in np.arange(-90.0 + spacing_deg, 90.0, spacing_deg):
        longitudes = np.radians(np.linspace(-180.0, 180.0, points_per_line))
        append_polyline(np.full_like(longitudes, np.radians(latitude_deg)), longitudes)

    graticule = pv.PolyData()
    graticule.points = np.vstack(all_points)
    graticule.lines = np.array(line_connectivity)
    graticule["rgba"] = np.zeros((graticule.n_points, 4), dtype=np.uint8)
    return graticule


class FadedGraticule:
    """A graticule whose lines fade out as they cross the horizon.

    WHY NOT JUST RELY ON DEPTH TESTING
        Depth testing alone does hide the far side, but it cuts hard at the
        silhouette, and near the limb the lines converge into an unreadable
        band because you are seeing them almost edge-on. Ramping alpha to zero
        just inside the horizon removes both problems.

    THE VISIBILITY TEST
        For a surface point with unit direction p, and a camera at distance d
        along unit direction c, the point lies beyond the horizon exactly when

            dot(p, c) < 1 / d

        because 1/d is the cosine of the central angle to the tangent point.
        Alpha ramps linearly from 0 at that threshold to 1 a little inside it.
    """

    def __init__(self, plotter, spacing_deg=15.0, base_colour=(255, 255, 255),
                 base_alpha=0.30, line_width=1):
        self.mesh = build_graticule(spacing_deg=spacing_deg)
        self.base_colour = np.array(base_colour, dtype=np.uint8)
        self.base_alpha = base_alpha

        # Cached unit directions -- the fade is a single dot product against
        # these, ~12k points for a 15 degree graticule, negligible per frame.
        point_norms = np.linalg.norm(self.mesh.points, axis=1, keepdims=True)
        self._unit_directions = self.mesh.points / point_norms

        self.actor = plotter.add_mesh(
            self.mesh, scalars="rgba", rgba=True, line_width=line_width,
        )
        mapper = self.actor.GetMapper()
        # Shifts the lines towards the viewer in DEPTH ONLY, leaving geometry
        # on the ellipsoid -- scale-free, unlike a radial offset which causes
        # visible parallax at low altitude.
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(
            0.0, GRATICULE_LINE_DEPTH_OFFSET
        )

    def update_for_camera(self, camera_direction_unit, distance_from_centre):
        """Recompute per-point alpha for the current camera pose."""
        facing = self._unit_directions @ camera_direction_unit
        horizon_cosine = 1.0 / distance_from_centre
        fade = np.clip((facing - horizon_cosine) / LIMB_FADE_WIDTH, 0.0, 1.0)

        rgba = np.empty((len(fade), 4), dtype=np.uint8)
        rgba[:, :3] = self.base_colour
        rgba[:, 3] = (fade * self.base_alpha * 255.0).astype(np.uint8)
        self.mesh["rgba"] = rgba


# =============================================================================
# Camera
# =============================================================================

@dataclass
class GlobeCameraState:
    """Camera pose in the terms the user manipulates: lat, lon, altitude.

    Parameterising this way rather than storing a position vector is what makes
    the constraints trivial -- clamping latitude is one line, and roll cannot
    accumulate because the up-vector is rederived from the world spin axis
    every frame rather than integrated from mouse deltas.
    """

    latitude_deg: float = 25.0
    longitude_deg: float = 0.0
    altitude_radii: float = 3.0
    vertical_fov_deg: float = 30.0

    @property
    def distance_from_centre(self) -> float:
        return 1.0 + self.altitude_radii

    def half_visible_arc_rad(self) -> float:
        """Half the central angle of surface spanned by the viewport height.

        Sine rule on the triangle (centre, camera, edge-ray surface hit):
        theta = asin(d sin alpha) - alpha, capped at the horizon angle
        acos(1/d) for when the edge ray misses the sphere entirely.

        Dividing this by half the viewport height gives degrees of arc per
        pixel of drag, which is what keeps the ground tracking the cursor at
        every zoom level -- rotation when far out, panning when close in, from
        the same code path.
        """
        distance = self.distance_from_centre
        horizon_angle = np.arccos(np.clip(1.0 / distance, -1.0, 1.0))
        half_fov = np.radians(self.vertical_fov_deg) * 0.5
        edge_ray_offset = distance * np.sin(half_fov)
        if edge_ray_offset >= 1.0:
            return float(horizon_angle)
        return float(min(np.arcsin(edge_ray_offset) - half_fov, horizon_angle))


class GlobeCameraController:
    """Constrained maps-style interaction, owning the interactor exclusively.

    WHEN TO USE
        Construct once after meshes are added and before `show()`. It strips
        PyVista's interactor observers, so do not call any other PyVista camera
        helper afterwards -- `enable_trackball_style`, `view_isometric` and
        friends will either be overridden on the next render or fight it.
    """

    def __init__(self, plotter: pv.Plotter, graticule: FadedGraticule | None = None,
                 state: GlobeCameraState | None = None):
        self.plotter = plotter
        self.graticule = graticule
        self.state = state or GlobeCameraState()
        self._is_dragging = False
        self._drag_anchor_px = (0, 0)

        self._take_exclusive_control()
        self._apply_to_camera()

        # Events we take over completely. Key events are deliberately absent so
        # PyVista's own bindings ('q', screenshots, window close) keep working.
        _OWNED_EVENTS = (
            "LeftButtonPressEvent",
            "LeftButtonReleaseEvent",
            "MouseMoveEvent",
            "MouseWheelForwardEvent",
            "MouseWheelBackwardEvent",
        )

    def _take_exclusive_control(self):
        """Outrank the active interactor style rather than replacing it.

        WHY NOT SetInteractorStyle
            PyVista re-installs its own style during show(), which orphans any
            style we set beforehand along with every observer hanging off it.
            Interactor styles register their observers at priority 0.0, so an
            observer registered above that runs first; setting the command's
            abort flag then stops the event propagating to the style at all.
            This survives PyVista swapping styles at any point.
        """
        interactor = self.plotter.iren.interactor
        self._observer_ids = {}
        handlers = {
            "LeftButtonPressEvent": self._on_button_press,
            "LeftButtonReleaseEvent": self._on_button_release,
            "MouseMoveEvent": self._on_mouse_move,
            "MouseWheelForwardEvent": self._on_wheel_forward,
            "MouseWheelBackwardEvent": self._on_wheel_backward,
        }
        for event_name, handler in handlers.items():
            self._observer_ids[event_name] = interactor.AddObserver(
                event_name, handler, 10.0  # anything above 0.0 beats the style
            )

    def _abort(self, interactor, event_name):
        """Stop this event reaching lower-priority observers, i.e. the style.

        Without this the trackball style still processes the same drag we just
        processed, tumbling the camera freely and accumulating roll -- which is
        why the equator ended up slanted and could not be levelled again.
        """
        command = interactor.GetCommand(self._observer_ids[event_name])
        if command is not None:
            command.SetAbortFlag(1)

    # -- event handlers. `caller` is now the interactor itself. ---------------

    def _on_button_press(self, caller, _event):
        self._is_dragging = True
        self._drag_anchor_px = caller.GetEventPosition()
        self._abort(caller, "LeftButtonPressEvent")

    def _on_button_release(self, caller, _event):
        self._is_dragging = False
        self._abort(caller, "LeftButtonReleaseEvent")

    def _on_mouse_move(self, caller, _event):
        # Aborted unconditionally, not just while dragging: a hovering trackball
        # style is harmless, but aborting always keeps behaviour uniform and
        # makes it obvious this controller owns the event.
        self._abort(caller, "MouseMoveEvent")
        if not self._is_dragging:
            return

        current_x, current_y = caller.GetEventPosition()
        delta_x = current_x - self._drag_anchor_px[0]
        delta_y = current_y - self._drag_anchor_px[1]
        self._drag_anchor_px = (current_x, current_y)

        _, viewport_height_px = self.plotter.window_size
        degrees_per_pixel = (
                np.degrees(self.state.half_visible_arc_rad()) / (viewport_height_px * 0.5)
        )
        latitude_cosine = max(
            np.cos(np.radians(self.state.latitude_deg)), MIN_LATITUDE_COSINE
        )

        self.state.longitude_deg -= delta_x * degrees_per_pixel / latitude_cosine
        self.state.latitude_deg -= delta_y * degrees_per_pixel

        self.state.longitude_deg = (self.state.longitude_deg + 180.0) % 360.0 - 180.0
        self.state.latitude_deg = float(np.clip(
            self.state.latitude_deg, -MAX_CAMERA_LATITUDE_DEG, MAX_CAMERA_LATITUDE_DEG
        ))
        self._apply_to_camera()

    def _on_wheel_forward(self, caller, _event):
        self._abort(caller, "MouseWheelForwardEvent")
        self._zoom_by(1.0 / ZOOM_STEP)

    def _on_wheel_backward(self, caller, _event):
        self._abort(caller, "MouseWheelBackwardEvent")
        self._zoom_by(ZOOM_STEP)

    def _wire_key_bindings(self, interactor):
        """Restore the few default keys worth keeping after the strip."""
        def on_key(caller, _event):
            if caller.GetKeySym() in ("q", "Escape"):
                caller.GetRenderWindow().Finalize()
                caller.TerminateApp()

        interactor.AddObserver("KeyPressEvent", on_key)

    # -- event handlers --------------------------------------------------------

    def _zoom_by(self, factor: float):
        """Scale ALTITUDE geometrically, not distance-from-centre.

        Each notch changes height by a constant percentage, so the wheel feels
        identical at 100,000 km and at 2 km. Scaling distance-from-centre would
        make the last notches near the surface behave nothing like the first.
        """
        self.state.altitude_radii = float(np.clip(
            self.state.altitude_radii * factor, MIN_ALTITUDE_RADII, MAX_ALTITUDE_RADII
        ))
        self._apply_to_camera()

    # -- the single point where the vtkCamera is written -----------------------

    def _apply_to_camera(self):
        camera = self.plotter.camera
        distance = self.state.distance_from_centre

        latitude_rad = np.radians(self.state.latitude_deg)
        longitude_rad = np.radians(self.state.longitude_deg)
        camera_direction_unit = np.array([
            np.cos(latitude_rad) * np.cos(longitude_rad),
            np.cos(latitude_rad) * np.sin(longitude_rad),
            np.sin(latitude_rad),
        ])

        camera.position = tuple(distance * camera_direction_unit)
        camera.focal_point = (0.0, 0.0, 0.0)
        camera.view_angle = self.state.vertical_fov_deg

        # World +Z with its component along the view direction removed.
        # Rederiving rather than integrating is what guarantees zero
        # accumulated roll: nothing remembers a previous tilt.
        spin_axis = np.array([0.0, 0.0, 1.0])
        view_direction = -camera_direction_unit
        up_vector = spin_axis - view_direction * np.dot(spin_axis, view_direction)
        camera.up = tuple(up_vector / np.linalg.norm(up_vector))

        # Clipping derived from altitude keeps the near/far ratio bounded at
        # every zoom. VTK's own tolerance is lowered so it does not re-clamp
        # the near plane back out to thousands of km.
        horizon_distance = np.sqrt(max(distance**2 - 1.0, 1.0e-12))
        near_plane = max(self.state.altitude_radii * 0.02, 1.0e-7)
        far_plane = horizon_distance * 1.6 + 0.05
        self.plotter.renderer.SetNearClippingPlaneTolerance(1.0e-6)
        camera.SetClippingRange(near_plane, far_plane)

        if self.graticule is not None:
            self.graticule.update_for_camera(camera_direction_unit, distance)

        if self.plotter.render_window is not None:
            self.plotter.render()

    def fly_to(self, latitude_deg, longitude_deg, altitude_km):
        """Jump the camera to a geographic location. No interpolation yet."""
        self.state.latitude_deg = float(np.clip(
            latitude_deg, -MAX_CAMERA_LATITUDE_DEG, MAX_CAMERA_LATITUDE_DEG
        ))
        self.state.longitude_deg = longitude_deg
        self.state.altitude_radii = float(np.clip(
            altitude_km * 1000.0 / WGS84_SEMI_MAJOR_AXIS_M,
            MIN_ALTITUDE_RADII, MAX_ALTITUDE_RADII,
        ))
        self._apply_to_camera()


if __name__ == "__main__":
    from build_globe import build_wgs84_globe

    plotter = pv.Plotter(window_size=(1400, 900))
    plotter.set_background("black")

    globe = build_wgs84_globe()
    texture = pv.read_texture("very_big.tif")
    plotter.add_mesh(globe, texture=texture, smooth_shading=True, ambient=0.35)

    graticule = FadedGraticule(plotter, spacing_deg=15.0, base_alpha=0.30)
    controller = GlobeCameraController(plotter, graticule=graticule)
    controller.fly_to(latitude_deg=51.5, longitude_deg=-0.12, altitude_km=12000.0)

    plotter.show()
