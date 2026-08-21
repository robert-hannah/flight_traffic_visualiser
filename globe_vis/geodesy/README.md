# geodesy

Pure maths on the WGS84 ellipsoid. **numpy and the stdlib only** — no VTK, no Qt,
no application state. Everything here is a function of its arguments, which is
why it carries the densest test coverage in the project.

| Module | Contains |
|---|---|
| `wgs84.py` | Constants, geodetic ↔ ECEF, geocentric ↔ geodetic latitude, surface radius |
| `frames.py` | `NedFrame`, `ned_basis`, `body_to_ned_rotation`, `GeodeticPlacement`, `placement_matrix` |
| `horizon.py` | Horizon distance and angle, visible cap, mutual visibility between two points |
| `raycast.py` | Ray–ellipsoid intersection, and where a view ray meets the ground |

## Before you change anything here

- **Two latitudes exist and they are not interchangeable.** Geodetic is what a
  chart prints; geocentric is the angle at the earth's centre. They differ by up
  to 11 arcminutes — 21 km on the ground. Anything crossing between "a place" and
  "a direction" goes through `geodetic_to_geocentric_latitude_rad`.
- **NED means altitude is negative z.** A point 1 km above the frame origin is
  `(0, 0, -1000)`. This catches everyone once.
- **A rebase rotates as well as translates.** The basis turns with the origin's
  latitude and longitude, so local coordinates are meaningless against a
  different frame. Store positions geodetically and re-derive.
- Units are in every identifier: `_m`, `_km`, `_rad`, `_deg`, `_radii`. Keep it
  up — it is the one convention that makes this code readable.

Horizon maths treats the earth as a sphere of whatever radius is passed in
(the local surface radius, not a fixed 1.0). Flattening matters for placing
geometry, not for fades and clip planes.
