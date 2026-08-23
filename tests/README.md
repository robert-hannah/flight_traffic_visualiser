# tests

```bash
venv/bin/pytest          # everything headless — no display, ~2 s
venv/bin/pytest -m gui   # the shell, in a real window
```

GUI tests are **deselected by default**. `QtInteractor` segfaults under the
offscreen Qt platform (exit 139, not an exception), so they need a real GL
surface and are opt-in via the `gui` marker.

Configuration is `[tool:pytest]` in **`setup.cfg`** — including the marker, the
default deselection and `pythonpath = .`, which is what lets tests import
`globe_vis` with nothing installed. It is not in `setup.py`; pytest never reads
that file. `pytest` prints the file it used as `configfile:` in its header if
you ever need to check.

## What lives where

| Area | Files |
|---|---|
| Geodesy | `test_wgs84`, `test_frames`, `test_horizon`, `test_raycast` |
| Data | `test_track`, `test_sources`, `test_pose`, `test_ingest` |
| Cameras | `test_camera_state`, `test_camera_modes`, `test_derive`, `test_flight` |
| Scene | `test_traffic_and_trails`, `test_graticule_fade`, `test_aircraft` |
| App | `test_app_state`, `test_telemetry`, `test_roster` |
| Shell | `test_ui_shell` (all `gui`), `test_theme`, `test_data_page` |
| Composition | `test_composition` — `main.py`'s own helpers: `--fps`, the MERGED pill |

## Conventions

- **Name the behaviour, not the method.** `test_a_position_report_does_not_clear_the_selection`
  beats `test_set_rows`. Where the reason is non-obvious, the docstring says
  *why it matters*, not what the code does.
- **Fakes, not mocks.** `test_app_state` drives the real `AppState` against a
  fake scene and camera controller — which is the point of the command layer.
- **Inject the clock.** Anything time-dependent takes a callable, so tests are
  deterministic. Only `test_ingest` waits on real threads, with a deadline.
- Some tests are **structural guards** rather than behaviour: no colour literals
  outside the theme, no world positions in local-layer vertex arrays, no VTK or
  Qt reachable from `app` and `data`. They fail loudly when a layering rule is
  broken, which is the only time anyone finds out otherwise.

## Screenshotting

`QWidget.grab()` cannot capture a `QOpenGLWidget`'s surface — the render view
comes out black. Use `interactor.screenshot(path)` for the GL side and `grab()`
for the surrounding chrome.

## Careful with coordinates in GUI tests

VTK display coordinates are **device pixels from the bottom**; Qt widget
coordinates are **logical points from the top**. On a 2× display those differ by
a factor of two. `screen_position_of` in `test_ui_shell` does the conversion —
use it rather than mixing frames.
