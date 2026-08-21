from __future__ import annotations

from typing import Iterable

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from globe_vis.cameras.derive import ViewGeometry
from globe_vis.data.track import Track
from globe_vis.geodesy.horizon import mutual_visibility_cosine
from globe_vis.geodesy.wgs84 import geodetic_to_ecef_radii

# Live data gets the accent colour; everything else on the globe stays neutral.
TRAFFIC_COLOUR = (255, 176, 64)
FOCUS_COLOUR = (255, 255, 255)

# Symbol length on screen, held constant at every zoom. A true-scale airliner is
# well under a pixel from orbit and still only a few pixels from 40 km up, so map
# symbology beats scale realism here - the point is reading the picture, and real
# airframes take over at close range on the local layer.
SYMBOL_LENGTH_PX = 22.0
FOCUS_SYMBOL_SCALE = 1.35

# Width of the fade at the horizon, in cosine. Aircraft wink out over a degree or
# so of arc rather than vanishing between one frame and the next.
VISIBILITY_FADE_WIDTH = 2.0e-4

# How far from an aircraft a click still counts as hitting it. A shade under the
# symbol's own length: generous enough for a moving target, tight enough that two
# aircraft in a stack do not both answer.
PICK_TOLERANCE_PX = 18.0

# Plan-view airliner silhouette, nose along +y, right wing along +x, one unit
# from nose to tail. Split into convex pieces so each fan-triangulates cleanly.
_FUSELAGE = ((0.0, 0.50), (0.055, 0.26), (0.055, -0.36), (0.0, -0.50), (-0.055, -0.36),
             (-0.055, 0.26))
_WING = ((0.03, 0.08), (0.50, -0.18), (0.50, -0.27), (0.03, -0.15))
_TAILPLANE = ((0.02, -0.30), (0.23, -0.44), (0.23, -0.51), (0.02, -0.43))


def _mirrored(polygon: tuple[tuple[float, float], ...]) -> tuple[tuple[float, float], ...]:
    """Reflect a polygon across the fuselage, keeping its winding order."""
    return tuple((-x, y) for x, y in reversed(polygon))


def _build_symbol_template() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Flatten the silhouette into (vertices, triangles) once at import.

    Returns vertices of shape (V, 2) in symbol units and triangles of shape
    (T, 3) indexing them.
    """
    polygons = (_FUSELAGE, _WING, _mirrored(_WING), _TAILPLANE, _mirrored(_TAILPLANE))
    vertices: list[tuple[float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    for polygon in polygons:
        first = len(vertices)
        vertices.extend(polygon)
        # Fan from the first vertex; every piece above is convex, so this is safe.
        triangles.extend(
            (first, first + index, first + index + 1) for index in range(1, len(polygon) - 1)
        )
    return np.array(vertices, dtype=float), np.array(triangles, dtype=np.int64)


SYMBOL_VERTICES_2D, SYMBOL_TRIANGLES = _build_symbol_template()
SYMBOL_VERTEX_COUNT = len(SYMBOL_VERTICES_2D)


def local_tangent_axes(
    positions_radii: NDArray[np.float64], headings_rad: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Forward and right unit vectors lying flat on the globe, shape (N, 3) each.

    Geocentric rather than geodetic vertical: the 0.19 degree difference tilts a
    symbol by less than its own antialiasing.
    """
    up_unit = positions_radii / np.linalg.norm(positions_radii, axis=1, keepdims=True)

    spin_axis = np.array([0.0, 0.0, 1.0])
    east = np.cross(spin_axis, up_unit)
    east_norm = np.linalg.norm(east, axis=1, keepdims=True)
    # Directly over a pole every direction is south, so pick one arbitrarily.
    east = np.where(east_norm > 1.0e-9, east / np.maximum(east_norm, 1.0e-30),
                    np.array([1.0, 0.0, 0.0]))
    north = np.cross(up_unit, east)

    sin_heading = np.sin(headings_rad)[:, None]
    cos_heading = np.cos(headings_rad)[:, None]
    forward = north * cos_heading + east * sin_heading
    right = east * cos_heading - north * sin_heading
    return forward, right


class TrafficGlyphs:
    """Every known aircraft as a plan-view symbol lying flat on the globe.

    WHY LAYER 0 AND NOT THE LOCAL LAYER
        Symbols belong with the globe, where 0.76 m of float32 quantisation is
        invisible and where the earth can occlude them. The local layer is drawn
        unconditionally over everything, so far-side traffic would show straight
        through the planet.

    WHY THE GEOMETRY IS REBUILT ON CAMERA MOVES AND NOT ONLY ON DATA
        The symbols hold a constant size in pixels, so their world size depends
        on how far away the camera is. A few dozen vertices per aircraft is
        nothing for numpy to rebuild - a fleet of 500 is 11k vertices, well under
        a millisecond - and the alternative is symbols that vanish as you zoom.
    """

    def __init__(
        self,
        plotter: pv.Plotter,
        colour: tuple[int, int, int] = TRAFFIC_COLOUR,
        focus_colour: tuple[int, int, int] = FOCUS_COLOUR,
        symbol_length_px: float = SYMBOL_LENGTH_PX,
    ):
        self.colour = np.array(colour, dtype=np.uint8)
        self.focus_colour = np.array(focus_colour, dtype=np.uint8)
        self.symbol_length_px = symbol_length_px

        self._positions_radii = np.zeros((0, 3))
        self._headings_rad = np.zeros(0)
        self._is_focus = np.zeros(0, dtype=bool)
        # Kept alongside the arrays so a symbol can stand down when its aircraft
        # is being drawn as geometry instead.
        self._icao_addresses: list[str] = []
        # Picking state: which aircraft the earth is hiding, and the view they
        # were last drawn in.
        self._over_the_horizon = np.zeros(0, dtype=bool)
        self._last_view: ViewGeometry | None = None
        self._is_empty = True

        self.mesh = pv.PolyData()
        self._install_placeholder()
        self.actor = plotter.add_mesh(self.mesh, scalars="rgba", rgba=True, lighting=False)

    @property
    def aircraft_count(self) -> int:
        """How many aircraft currently have a symbol."""
        return len(self._positions_radii)

    def set_tracks(self, tracks: Iterable[Track], focus_icao: str | None = None) -> None:
        """Take the latest report of each track. Geometry waits for the camera."""
        latitudes_rad, longitudes_rad, altitudes_m, headings_rad, is_focus = [], [], [], [], []
        self._icao_addresses = []
        for track in tracks:
            latest = track.latest
            if latest is None:
                continue
            latitudes_rad.append(np.radians(latest.latitude_deg))
            longitudes_rad.append(np.radians(latest.longitude_deg))
            altitudes_m.append(latest.altitude_m)
            headings_rad.append(np.radians(latest.ground_track_deg))
            is_focus.append(track.icao_address == focus_icao)
            self._icao_addresses.append(track.icao_address)

        self._is_empty = not latitudes_rad
        if self._is_empty:
            self._positions_radii = np.zeros((0, 3))
            self._headings_rad = np.zeros(0)
            self._is_focus = np.zeros(0, dtype=bool)
            self._install_placeholder()
            return

        self._positions_radii = geodetic_to_ecef_radii(
            np.array(latitudes_rad), np.array(longitudes_rad), np.array(altitudes_m)
        )
        self._headings_rad = np.array(headings_rad)
        self._is_focus = np.array(is_focus, dtype=bool)

    def _install_placeholder(self) -> None:
        """Stand in for an empty fleet.

        PyVista rejects zero-length point arrays, so nothing-to-draw is one
        transparent point at the earth's centre belonging to no face.
        """
        self.mesh.points = np.zeros((1, 3))
        self.mesh.faces = np.empty(0, dtype=np.int64)
        self.mesh["rgba"] = np.zeros((1, 4), dtype=np.uint8)

    def update_for_camera(
        self, view: ViewGeometry, suppressed_icao_addresses: frozenset[str] = frozenset()
    ) -> None:
        """Rebuild the symbols at the size and orientation this view calls for.

        Aircraft in `suppressed_icao_addresses` are being drawn as geometry on
        the local layer, so their symbol stands down rather than sitting on the
        airframe like a sticker.
        """
        if self._is_empty:
            return

        # Kept so a click can be tested against the same view the user saw.
        self._last_view = view
        forward, right = local_tangent_axes(self._positions_radii, self._headings_rad)

        # One symbol length in scene units, per aircraft, from its own range - so
        # a nearer aircraft is not drawn larger than a distant one.
        ranges_radii = np.linalg.norm(
            self._positions_radii - view.camera_position_radii, axis=1
        )
        scales = (self.symbol_length_px * view.radii_per_pixel_at_unit_range * ranges_radii
                  * np.where(self._is_focus, FOCUS_SYMBOL_SCALE, 1.0))

        # (N, V, 3): every symbol vertex laid out in the aircraft's tangent plane.
        symbol_x = SYMBOL_VERTICES_2D[None, :, 0, None]
        symbol_y = SYMBOL_VERTICES_2D[None, :, 1, None]
        offsets = symbol_x * right[:, None, :] + symbol_y * forward[:, None, :]
        vertices = self._positions_radii[:, None, :] + scales[:, None, None] * offsets

        aircraft_count = len(self._positions_radii)
        triangles = (SYMBOL_TRIANGLES[None, :, :]
                     + (np.arange(aircraft_count) * SYMBOL_VERTEX_COUNT)[:, None, None])
        faces = np.hstack([
            np.full((triangles.size // 3, 1), 3, dtype=np.int64), triangles.reshape(-1, 3)
        ]).ravel()

        self.mesh.points = vertices.reshape(-1, 3)
        self.mesh.faces = faces
        self.mesh["rgba"] = self._vertex_colours(view, suppressed_icao_addresses)

    def _vertex_colours(
        self, view: ViewGeometry, suppressed_icao_addresses: frozenset[str]
    ) -> NDArray[np.uint8]:
        """Colour per vertex, hiding aircraft the earth's bulge has swallowed."""
        directions_unit = self._positions_radii / np.linalg.norm(
            self._positions_radii, axis=1, keepdims=True
        )
        facing = directions_unit @ view.camera_direction_unit
        visibility_cosine = mutual_visibility_cosine(
            view.distance_from_centre_radii,
            np.linalg.norm(self._positions_radii, axis=1),
            view.surface_radius_radii,
        )
        visible = np.clip((facing - visibility_cosine) / VISIBILITY_FADE_WIDTH, 0.0, 1.0)
        # Kept before suppression is applied: an aircraft drawn as an airframe is
        # still there to be clicked, it just is not wearing its symbol.
        self._over_the_horizon = visible <= 0.0
        if suppressed_icao_addresses:
            drawn_as_geometry = np.array(
                [address in suppressed_icao_addresses for address in self._icao_addresses]
            )
            visible = np.where(drawn_as_geometry, 0.0, visible)

        rgba = np.zeros((len(self._positions_radii), 4), dtype=np.uint8)
        rgba[:, :3] = np.where(self._is_focus[:, None], self.focus_colour, self.colour)
        rgba[:, 3] = (visible * 255.0).astype(np.uint8)
        # Every vertex of a symbol shares its aircraft's colour.
        return np.repeat(rgba, SYMBOL_VERTEX_COUNT, axis=0)

    def pick(
        self, renderer, x_px: float, y_px: float, tolerance_px: float = PICK_TOLERANCE_PX
    ) -> str | None:
        """The aircraft nearest a click, or None if the click missed everything.

        WHY NOT A vtkPicker
            A hardware pick hits geometry exactly, which for a 22 px symbol on a
            moving target means most clicks miss. Projecting each aircraft to the
            screen and taking the nearest within a tolerance is both kinder to
            the user and independent of whether the aircraft happens to be drawn
            as a symbol or as an airframe at the time.

        Coordinates are VTK display pixels: origin bottom-left, and DEVICE pixels
        rather than Qt's logical points, which differ by the device pixel ratio
        on a scaled display. That is the frame the interactor reports a click in,
        so a click can be passed straight through - but anything coming from Qt
        directly has to be scaled first.
        """
        if self._is_empty or self._last_view is None:
            return None

        view = self._last_view
        nearest_icao, nearest_distance_px = None, tolerance_px

        for index, icao_address in enumerate(self._icao_addresses):
            if self._over_the_horizon[index]:
                continue
            position_radii = self._positions_radii[index]
            # Something behind the camera still projects to a plausible-looking
            # screen point, so reject it before asking VTK where it landed.
            if np.dot(position_radii - view.camera_position_radii,
                      view.view_direction_unit) <= 0.0:
                continue

            renderer.SetWorldPoint(*position_radii, 1.0)
            renderer.WorldToDisplay()
            screen_x, screen_y, _ = renderer.GetDisplayPoint()
            distance_px = float(np.hypot(screen_x - x_px, screen_y - y_px))
            if distance_px < nearest_distance_px:
                nearest_icao, nearest_distance_px = icao_address, distance_px

        return nearest_icao

    def set_visible(self, visible: bool) -> None:
        """Show or hide all traffic without rebuilding it."""
        self.actor.SetVisibility(visible)
