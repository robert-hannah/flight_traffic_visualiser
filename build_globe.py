import numpy as np
import pyvista as pv

# WGS84 defining parameters
WGS84_SEMI_MAJOR_AXIS_M = 6_378_137.0
WGS84_FLATTENING = 1.0 / 298.257223563
WGS84_ECCENTRICITY_SQ = WGS84_FLATTENING * (2.0 - WGS84_FLATTENING)


def geodetic_to_ecef(latitude_rad, longitude_rad, height_m=0.0):
    """Convert geodetic coordinates to Earth-Centred Earth-Fixed metres.

    Vectorised over numpy arrays. `prime_vertical_radius` is the distance from
    the point to the spin axis along the local ellipsoid normal — it is what
    makes this an ellipsoid rather than a sphere.
    """
    sin_lat = np.sin(latitude_rad)
    prime_vertical_radius = WGS84_SEMI_MAJOR_AXIS_M / np.sqrt(
        1.0 - WGS84_ECCENTRICITY_SQ * sin_lat**2
    )
    xy_radius = (prime_vertical_radius + height_m) * np.cos(latitude_rad)
    return np.column_stack([
        xy_radius * np.cos(longitude_rad),
        xy_radius * np.sin(longitude_rad),
        (prime_vertical_radius * (1.0 - WGS84_ECCENTRICITY_SQ) + height_m) * sin_lat,
    ])


def build_wgs84_globe(latitude_steps=181, longitude_steps=361):
    """Build a textured WGS84 ellipsoid as a PyVista StructuredGrid.

    Scaled to units of semi-major axes (1.0 = equatorial radius) to keep the
    depth buffer usable when the camera sits metres from an aircraft model.
    Longitude runs the full -180..180 inclusive so the antimeridian column is
    duplicated and the texture seam closes cleanly.
    """
    latitudes = np.linspace(-np.pi / 2, np.pi / 2, latitude_steps)
    longitudes = np.linspace(-np.pi, np.pi, longitude_steps)
    lon_grid, lat_grid = np.meshgrid(longitudes, latitudes)

    points = geodetic_to_ecef(lat_grid.ravel(), lon_grid.ravel())
    grid = pv.StructuredGrid()
    grid.points = points / WGS84_SEMI_MAJOR_AXIS_M
    grid.dimensions = (longitude_steps, latitude_steps, 1)

    # Equirectangular mapping: u from longitude, v from GEODETIC latitude.
    grid.active_texture_coordinates = np.column_stack([
        (lon_grid.ravel() + np.pi) / (2.0 * np.pi),
        (lat_grid.ravel() + np.pi / 2) / np.pi,
    ]).astype(np.float32)
    return grid


# globe = build_wgs84_globe()
# texture = pv.read_texture("map.jpg")
#
# plotter = pv.Plotter()
# plotter.add_mesh(globe, texture=texture, smooth_shading=True)
# plotter.show()