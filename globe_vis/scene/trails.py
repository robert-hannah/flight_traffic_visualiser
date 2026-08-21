from __future__ import annotations

from typing import Iterable

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from globe_vis.cameras.derive import ViewGeometry
from globe_vis.data.track import Track
from globe_vis.geodesy.horizon import mutual_visibility_cosine
from globe_vis.geodesy.wgs84 import geodetic_to_ecef_radii
from globe_vis.scene.traffic import TRAFFIC_COLOUR, VISIBILITY_FADE_WIDTH

TRAIL_MAX_ALPHA = 0.8
TRAIL_LINE_WIDTH_PX = 4

# Alpha at the oldest end, as a fraction of the newest. Fading fully to zero
# looks elegant close up and loses the trail entirely from orbit, where the whole
# history is only a few pixels long - so the tail keeps a readable floor.
TRAIL_TAIL_ALPHA_FRACTION = 0.3

# A trail needs at least two points to be a line at all; a few more than that
# before it is worth drawing.
MIN_TRAIL_POINTS = 8


class Trails:
    """Position history for every track, as one mesh of many polylines.

    One mesh rather than one actor per aircraft: a few hundred actors is a few
    hundred draw calls a frame. Rebuilt wholesale on each update, which at the
    ~1 Hz data rate costs a millisecond or two of numpy for a few hundred
    aircraft - ring buffers with fixed connectivity are the "proper" answer and
    are not worth it at this rate.

    Lives on the globe layer in scene units, so rebasing the local frame can
    never invalidate it, and 0.76 m of quantisation is far below a pixel.
    """

    def __init__(
        self,
        plotter: pv.Plotter,
        colour: tuple[int, int, int] = TRAFFIC_COLOUR,
        max_alpha: float = TRAIL_MAX_ALPHA,
        line_width_px: int = TRAIL_LINE_WIDTH_PX,
    ):
        self.colour = np.array(colour, dtype=np.uint8)
        self.max_alpha = max_alpha

        self.mesh = pv.PolyData()
        self._point_directions_unit = np.zeros((0, 3))
        self._point_distances_radii = np.zeros(0)
        # Per point, 0 at the oldest end of its trail rising to 1 at the aircraft.
        self._age_fade = np.zeros(0)
        self._is_empty = True
        # Built before the actor, because add_mesh needs the rgba array present.
        self._set_geometry(np.zeros((0, 3)), np.zeros(0), np.empty(0, dtype=np.int64))

        self.actor = plotter.add_mesh(
            self.mesh, scalars="rgba", rgba=True, line_width=line_width_px,
        )

    def set_tracks(self, tracks: Iterable[Track]) -> None:
        """Rebuild every trail from the track histories."""
        trail_points: list[NDArray[np.float64]] = []
        age_fades: list[NDArray[np.float64]] = []
        line_connectivity: list[int] = []
        next_point_index = 0

        for track in tracks:
            if len(track.history) < MIN_TRAIL_POINTS:
                continue
            latitudes_rad, longitudes_rad, altitudes_m = track.history_geodetic()
            points_radii = geodetic_to_ecef_radii(latitudes_rad, longitudes_rad, altitudes_m)

            trail_points.append(points_radii)
            # Oldest point dim but still legible, newest at full strength.
            age_fades.append(np.linspace(TRAIL_TAIL_ALPHA_FRACTION, 1.0, len(points_radii)))
            # VTK polyline format: [count, i0, i1, ... ] repeated once per line.
            line_connectivity.append(len(points_radii))
            line_connectivity.extend(range(next_point_index, next_point_index + len(points_radii)))
            next_point_index += len(points_radii)

        if not trail_points:
            self._set_geometry(np.zeros((0, 3)), np.zeros(0), np.empty(0, dtype=np.int64))
            return

        self._set_geometry(
            np.vstack(trail_points), np.concatenate(age_fades), np.array(line_connectivity)
        )

    def _set_geometry(
        self,
        points_radii: NDArray[np.float64],
        age_fade: NDArray[np.float64],
        line_connectivity: NDArray[np.int64],
    ) -> None:
        self._is_empty = len(points_radii) == 0
        if self._is_empty:
            # PyVista rejects zero-length point arrays, so "no trails" is one
            # unused point at the earth's centre belonging to no line.
            points_radii = np.zeros((1, 3))
            age_fade = np.zeros(1)

        self.mesh.points = points_radii
        self.mesh.lines = line_connectivity
        self.mesh["rgba"] = np.zeros((len(points_radii), 4), dtype=np.uint8)

        self._point_distances_radii = np.linalg.norm(points_radii, axis=1)
        self._point_directions_unit = (
            np.zeros((1, 3)) if self._is_empty
            else points_radii / self._point_distances_radii[:, None]
        )
        self._age_fade = age_fade

    def update_for_camera(self, view: ViewGeometry) -> None:
        """Combine the tail fade with hiding whatever is over the horizon."""
        if self._is_empty:
            return

        facing = self._point_directions_unit @ view.camera_direction_unit
        visibility_cosine = mutual_visibility_cosine(
            view.distance_from_centre_radii, self._point_distances_radii,
            view.surface_radius_radii,
        )
        visible = np.clip((facing - visibility_cosine) / VISIBILITY_FADE_WIDTH, 0.0, 1.0)

        rgba = np.zeros((self.mesh.n_points, 4), dtype=np.uint8)
        rgba[:, :3] = self.colour
        rgba[:, 3] = (visible * self._age_fade * self.max_alpha * 255.0).astype(np.uint8)
        self.mesh["rgba"] = rgba

    def set_visible(self, visible: bool) -> None:
        """Show or hide all trails without rebuilding them."""
        self.actor.SetVisibility(visible)
