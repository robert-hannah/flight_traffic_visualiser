from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# WGS84 defining parameters (NIMA TR8350.2).
WGS84_SEMI_MAJOR_AXIS_M = 6_378_137.0
WGS84_FLATTENING = 1.0 / 298.257223563
WGS84_SEMI_MINOR_AXIS_M = WGS84_SEMI_MAJOR_AXIS_M * (1.0 - WGS84_FLATTENING)
WGS84_ECCENTRICITY_SQ = WGS84_FLATTENING * (2.0 - WGS84_FLATTENING)

# Second eccentricity squared, used by Bowring's inverse below.
WGS84_SECOND_ECCENTRICITY_SQ = WGS84_ECCENTRICITY_SQ / (1.0 - WGS84_ECCENTRICITY_SQ)


def metres_to_radii(distance_m: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Convert metres to scene units, where 1.0 is the WGS84 semi-major axis."""
    return distance_m / WGS84_SEMI_MAJOR_AXIS_M


def radii_to_metres(distance_radii: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Convert scene units back to metres."""
    return distance_radii * WGS84_SEMI_MAJOR_AXIS_M


def prime_vertical_radius_m(latitude_rad: float | NDArray[np.float64]) -> NDArray[np.float64]:
    """Distance from a surface point to the spin axis along the ellipsoid normal.

    This is the term that makes the maths an ellipsoid rather than a sphere.
    """
    sin_latitude = np.sin(latitude_rad)
    return WGS84_SEMI_MAJOR_AXIS_M / np.sqrt(1.0 - WGS84_ECCENTRICITY_SQ * sin_latitude**2)


def geodetic_to_geocentric_latitude_rad(
    latitude_rad: float | NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Convert geodetic latitude to the angle subtended at the earth's centre.

    The two differ by up to 11 arcminutes at 45 degrees, which is 21 km on the
    ground - so anywhere a latitude crosses between "a place on a chart" and "a
    direction from the centre", it has to go through here.

    arctan2 rather than a tangent ratio, which blows up at the poles.
    """
    return np.arctan2(
        (1.0 - WGS84_ECCENTRICITY_SQ) * np.sin(latitude_rad), np.cos(latitude_rad)
    )


def geocentric_to_geodetic_latitude_rad(
    latitude_rad: float | NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Convert a centre-subtended latitude angle back to geodetic."""
    return np.arctan2(
        np.sin(latitude_rad), (1.0 - WGS84_ECCENTRICITY_SQ) * np.cos(latitude_rad)
    )


def geocentric_surface_radius_radii(
    geocentric_latitude_rad: float | NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Distance from the centre to the ellipsoid surface, in scene units.

    Falls from 1.0 at the equator to 0.9966 at the poles - 21 km, which is why
    an altitude measured from a fixed radius of 1.0 is wrong by up to that much
    depending where you are. Takes GEOCENTRIC latitude, since it answers "how far
    out is the surface in this direction".
    """
    sin_latitude, cos_latitude = np.sin(geocentric_latitude_rad), np.cos(geocentric_latitude_rad)
    polar_radius_radii = WGS84_SEMI_MINOR_AXIS_M / WGS84_SEMI_MAJOR_AXIS_M
    return 1.0 / np.sqrt(cos_latitude**2 + (sin_latitude / polar_radius_radii) ** 2)


def geodetic_to_ecef_m(
    latitude_rad: float | NDArray[np.float64],
    longitude_rad: float | NDArray[np.float64],
    height_m: float | NDArray[np.float64] = 0.0,
) -> NDArray[np.float64]:
    """Convert geodetic coordinates to Earth-Centred Earth-Fixed metres, shape (N, 3).

    Vectorised over numpy arrays; scalars come back as a (1, 3) array.
    """
    sin_latitude = np.sin(latitude_rad)
    curvature_radius_m = prime_vertical_radius_m(latitude_rad)
    # Radius of the parallel through the point, i.e. its distance from the spin axis.
    equatorial_projection_m = (curvature_radius_m + height_m) * np.cos(latitude_rad)
    return np.column_stack([
        equatorial_projection_m * np.cos(longitude_rad),
        equatorial_projection_m * np.sin(longitude_rad),
        # The (1 - e^2) factor is the flattening of the normal's z-intercept.
        (curvature_radius_m * (1.0 - WGS84_ECCENTRICITY_SQ) + height_m) * sin_latitude,
    ])


def geodetic_to_ecef_radii(
    latitude_rad: float | NDArray[np.float64],
    longitude_rad: float | NDArray[np.float64],
    height_m: float | NDArray[np.float64] = 0.0,
) -> NDArray[np.float64]:
    """Convert geodetic coordinates to ECEF in scene units, shape (N, 3)."""
    return geodetic_to_ecef_m(latitude_rad, longitude_rad, height_m) / WGS84_SEMI_MAJOR_AXIS_M


def ecef_to_geodetic_m(
    points_ecef_m: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Invert `geodetic_to_ecef_m`, returning (latitude_rad, longitude_rad, height_m).

    Bowring's closed-form method: exact for a point on the ellipsoid and accurate
    to well under a millimetre at any altitude aircraft reach, so no iteration.
    Takes points of shape (N, 3); returns three arrays of shape (N,).
    """
    points_ecef_m = np.atleast_2d(points_ecef_m)
    x_m, y_m, z_m = points_ecef_m[:, 0], points_ecef_m[:, 1], points_ecef_m[:, 2]

    distance_from_axis_m = np.hypot(x_m, y_m)
    # Parametric ("reduced") latitude of the point projected onto the ellipsoid.
    parametric_latitude_rad = np.arctan2(
        z_m * WGS84_SEMI_MAJOR_AXIS_M, distance_from_axis_m * WGS84_SEMI_MINOR_AXIS_M
    )
    latitude_rad = np.arctan2(
        z_m + WGS84_SECOND_ECCENTRICITY_SQ * WGS84_SEMI_MINOR_AXIS_M
        * np.sin(parametric_latitude_rad) ** 3,
        distance_from_axis_m - WGS84_ECCENTRICITY_SQ * WGS84_SEMI_MAJOR_AXIS_M
        * np.cos(parametric_latitude_rad) ** 3,
    )
    longitude_rad = np.arctan2(y_m, x_m)

    curvature_radius_m = prime_vertical_radius_m(latitude_rad)
    cos_latitude = np.cos(latitude_rad)
    # Near the poles cos(lat) -> 0 makes the horizontal form ill-conditioned, so
    # take the height from the vertical component there instead.
    height_m = np.where(
        np.abs(cos_latitude) > 1.0e-6,
        distance_from_axis_m / np.where(cos_latitude == 0.0, 1.0, cos_latitude) - curvature_radius_m,
        np.abs(z_m) / np.maximum(np.abs(np.sin(latitude_rad)), 1.0e-12)
        - curvature_radius_m * (1.0 - WGS84_ECCENTRICITY_SQ),
    )
    return latitude_rad, longitude_rad, height_m
