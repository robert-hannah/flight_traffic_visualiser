# cameras

Where the camera is, how the user moves it, and how one pose becomes two
vtkCameras. Imports `geodesy` and `scene`; never `app` or `ui`.

| Module | Contains |
|---|---|
| `state.py` | `CameraMode`, `GlobeCameraState`. No VTK — the command layer imports this |
| `orbit.py` | `orbit_pose`, `ObliqueCameraState` |
| `cockpit.py` | `cockpit_pose`, `PilotCameraState` |
| `flight.py` | `CameraFlight` — the interpolated move between selections |
| `derive.py` | `CameraPose` → per-layer `LayerCamera`, `ViewGeometry`, clip ranges |
| `controller.py` | Interactor ownership, per-mode drag and zoom, the one place cameras are written |

## The shape of it

Every mode produces one `CameraPose` in ECEF scene units. `derive.py` splits it
across the two render layers. **The layers cannot share a vtkCamera**: they have
different world frames, and a vtkCamera carries a single clipping range, which is
the very thing the split exists to make different.

The global view is `orbit_pose` about the earth's centre — azimuth is longitude,
elevation is latitude. Not a coincidence to be tidied away: it is why there is
one orbit implementation rather than two.

## Traps

- **The controller outranks the interactor style.** Observers at priority 10.0
  set the abort flag so events never reach VTK's trackball. Do not call PyVista
  camera helpers (`enable_trackball_style`, `view_isometric`) afterwards.
- **`up` is rederived every frame**, never integrated, which is what makes
  accumulated roll impossible. Keep it that way.
- **Zoom is geometric** in every mode, so it feels the same at 100,000 km and
  2 km. What zoom *means* differs: altitude, orbit range, or field of view.
- `ViewGeometry` carries two directions. `camera_direction_unit` points from the
  earth's centre *to* the camera; `view_direction_unit` is where it is *looking*.
  In the attached views these have nothing to do with each other.
- Any manual input cancels an in-progress flight. A camera that resumes a
  journey you interrupted is worse than one that stops.
