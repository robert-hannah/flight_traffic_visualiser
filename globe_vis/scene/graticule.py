from __future__ import annotations

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from globe_vis.cameras.derive import ViewGeometry
from globe_vis.geodesy.horizon import horizon_cosine, visible_cap_cosine_span
from globe_vis.geodesy.wgs84 import geodetic_to_ecef_radii

# Width of the limb fade as a fraction of the visible cap. A fixed cosine width
# looks right at one altitude only: the cap spans 0.67 in cosine from 3 radii out
# but 1.6e-3 at 10 km, so a constant would leave the lines invisible down low.
# 0.05 reproduces the original look at the default altitude.
LIMB_FADE_FRACTION = 0.05

# Polygon offset units, negative meaning towards the viewer. Enough to clear the
# ellipsoid at every zoom, small enough not to lift far-side lines through it.
GRATICULE_LINE_DEPTH_OFFSET = -8.0

# How many minor intervals each major interval is divided into. 15 puts the minor
# lines on whole degrees, which is the unit positions are read and quoted in.
MINOR_GRATICULE_DIVISIONS = 15


def _is_multiple_of(value_deg: float, spacing_deg: float) -> bool:
    """True when a line lands on a multiple of the given spacing."""
    remainder = abs(value_deg) % spacing_deg
    return min(remainder, spacing_deg - remainder) < 1.0e-9


def build_graticule(
    spacing_deg: float = 15.0,
    points_per_line: int = 361,
    omit_spacing_deg: float | None = None,
) -> pv.PolyData:
    """Build lat/lon lines as one PolyData holding many polylines.

    One mesh rather than one actor per line: a hundred actors is a hundred draw
    calls per frame, which is measurable once aircraft animate on top. An 'rgba'
    point array is attached so per-point alpha can be rewritten each frame
    without rebuilding or re-adding the mesh.

    `omit_spacing_deg` drops lines that a coarser graticule already draws, so the
    minor mesh does not lay a second line over every major one - double-drawn
    lines read brighter than their neighbours and cost points for nothing.
    """
    line_points: list[NDArray[np.float64]] = []
    line_connectivity: list[int] = []
    next_point_index = 0

    def append_polyline(latitudes_rad, longitudes_rad) -> None:
        nonlocal next_point_index
        points = geodetic_to_ecef_radii(latitudes_rad, longitudes_rad)
        line_points.append(points)
        # VTK polyline format: [count, i0, i1, ... ] repeated once per line.
        line_connectivity.append(len(points))
        line_connectivity.extend(range(next_point_index, next_point_index + len(points)))
        next_point_index += len(points)

    def is_omitted(degrees: float) -> bool:
        return omit_spacing_deg is not None and _is_multiple_of(degrees, omit_spacing_deg)

    for longitude_deg in np.arange(-180.0, 180.0, spacing_deg):
        if is_omitted(longitude_deg):
            continue
        latitudes_rad = np.radians(np.linspace(-90.0, 90.0, points_per_line))
        append_polyline(latitudes_rad, np.full_like(latitudes_rad, np.radians(longitude_deg)))

    # Poles excluded: a parallel at +-90 degrees is a single point.
    for latitude_deg in np.arange(-90.0 + spacing_deg, 90.0, spacing_deg):
        if is_omitted(latitude_deg):
            continue
        longitudes_rad = np.radians(np.linspace(-180.0, 180.0, points_per_line))
        append_polyline(np.full_like(longitudes_rad, np.radians(latitude_deg)), longitudes_rad)

    graticule = pv.PolyData()
    graticule.points = np.vstack(line_points)
    graticule.lines = np.array(line_connectivity)
    graticule["rgba"] = np.zeros((graticule.n_points, 4), dtype=np.uint8)
    return graticule


def limb_fade_alpha(
    point_directions_unit: NDArray[np.float64],
    camera_direction_unit: NDArray[np.float64],
    distance_from_centre_radii: float,
    surface_radius_radii: float = 1.0,
) -> NDArray[np.float64]:
    """Per-point visibility ramp, 0 beyond the horizon rising to 1 inside it.

    A surface point with unit direction p is over the horizon when
    dot(p, camera_direction) < 1/d, because 1/d is the cosine of the central
    angle to the tangent point. Alpha ramps linearly from there inwards.
    Takes directions of shape (N, 3); returns shape (N,).
    """
    facing = point_directions_unit @ camera_direction_unit
    fade_width = LIMB_FADE_FRACTION * visible_cap_cosine_span(
        distance_from_centre_radii, surface_radius_radii
    )
    horizon = horizon_cosine(distance_from_centre_radii, surface_radius_radii)
    return np.clip((facing - horizon) / max(fade_width, 1.0e-12), 0.0, 1.0)


class FadedGraticule:
    """A lat/lon graticule whose lines fade out as they approach the horizon.

    WHY NOT JUST DEPTH TESTING
        Depth testing hides the far side but cuts hard at the silhouette, and
        near the limb the lines converge into an unreadable band because they are
        seen almost edge-on. Ramping alpha to zero just inside the horizon fixes
        both.
    """

    def __init__(
        self,
        plotter: pv.Plotter,
        spacing_deg: float = 15.0,
        base_colour: tuple[int, int, int] = (255, 255, 255),
        base_alpha: float = 0.30,
        line_width: int = 1,
        omit_spacing_deg: float | None = None,
        visible: bool = True,
    ):
        self.mesh = build_graticule(spacing_deg=spacing_deg, omit_spacing_deg=omit_spacing_deg)
        self.base_colour = np.array(base_colour, dtype=np.uint8)
        self.base_alpha = base_alpha
        self._visible = visible
        # Kept so a graticule switched back on can catch up on the frames it sat
        # out, rather than showing the alpha from wherever the camera last was.
        self._last_view: ViewGeometry | None = None

        # Cached once: the fade is then a single dot product per frame, about 12k
        # points at 15 degree spacing.
        point_norms = np.linalg.norm(self.mesh.points, axis=1, keepdims=True)
        self._point_directions_unit = self.mesh.points / point_norms

        self.actor = plotter.add_mesh(self.mesh, scalars="rgba", rgba=True, line_width=line_width)
        self.actor.SetVisibility(visible)
        mapper = self.actor.GetMapper()
        # Shifts the lines towards the viewer in DEPTH ONLY, leaving the geometry
        # on the ellipsoid. Scale-free, unlike a radial offset, which shows
        # visible parallax at low altitude.
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0.0, GRATICULE_LINE_DEPTH_OFFSET)

    def update_for_camera(self, view: ViewGeometry) -> None:
        """Recompute per-point alpha for the current camera pose.

        Skipped while hidden. This runs on every mouse-move of a drag, and the
        minor graticule is a couple of hundred thousand points - not something to
        rewrite and re-upload for an actor nobody is drawing.
        """
        self._last_view = view
        if self._visible:
            self._write_alpha(view)

    def _write_alpha(self, view: ViewGeometry) -> None:
        fade = limb_fade_alpha(
            self._point_directions_unit, view.camera_direction_unit,
            view.distance_from_centre_radii, view.surface_radius_radii,
        )
        rgba = np.empty((len(fade), 4), dtype=np.uint8)
        rgba[:, :3] = self.base_colour
        rgba[:, 3] = (fade * self.base_alpha * 255.0).astype(np.uint8)
        self.mesh["rgba"] = rgba

    def set_visible(self, visible: bool) -> None:
        """Show or hide the graticule without rebuilding it."""
        self.actor.SetVisibility(visible)
        self._visible = visible
        # Catch up on whatever the camera did while this was off.
        if visible and self._last_view is not None:
            self._write_alpha(self._last_view)
