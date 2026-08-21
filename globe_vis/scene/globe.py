from __future__ import annotations

import numpy as np
import pyvista as pv

from globe_vis.geodesy.wgs84 import geodetic_to_ecef_radii


def build_wgs84_globe(latitude_steps: int = 181, longitude_steps: int = 361) -> pv.StructuredGrid:
    """Build a textured WGS84 ellipsoid as a StructuredGrid, 1 degree spacing by default.

    Points are in scene units (1.0 = equatorial radius) rather than metres, which
    is what keeps the depth buffer usable when the camera sits metres from an
    aircraft. Longitude runs -180..180 inclusive so the antimeridian column is
    duplicated and the texture seam closes cleanly.
    """
    latitudes_rad = np.linspace(-np.pi / 2, np.pi / 2, latitude_steps)
    longitudes_rad = np.linspace(-np.pi, np.pi, longitude_steps)
    longitude_grid, latitude_grid = np.meshgrid(longitudes_rad, latitudes_rad)

    grid = pv.StructuredGrid()
    grid.points = geodetic_to_ecef_radii(latitude_grid.ravel(), longitude_grid.ravel())
    grid.dimensions = (longitude_steps, latitude_steps, 1)

    # Equirectangular mapping: u from longitude, v from GEODETIC latitude, which
    # is what Blue Marble and every other plate carree image is drawn against.
    grid.active_texture_coordinates = np.column_stack([
        (longitude_grid.ravel() + np.pi) / (2.0 * np.pi),
        (latitude_grid.ravel() + np.pi / 2) / np.pi,
    ]).astype(np.float32)
    return grid
