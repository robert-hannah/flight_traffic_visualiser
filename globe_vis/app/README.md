# app

The command layer: everything the UI can change, and the only place allowed to
change it. **Imports no VTK and no Qt at runtime** — the scene and camera types
come in under `TYPE_CHECKING`, and a test in a clean interpreter fails if that
stops being true.

| Module | Contains |
|---|---|
| `state.py` | `AppState` — focus, camera mode, layer visibility, sources, ingest |
| `telemetry.py` | `telemetry_rows` — the focused aircraft as label/value pairs, and the hover card's subset of them |
| `roster.py` | `roster_rows` — every track as a formatted list row |

## The contract

Panels call commands here; nothing in `ui/` touches an actor or the camera. That
keeps "what happens on focus change" — rebase, camera flight, hidden airframe,
symbol recolour — in one method instead of smeared across button callbacks, and
it means the whole application can be driven headless in a test.

Attributes are for **reading**. Write through the command methods or listeners
never hear about it. `add_listener` takes a plain callable, not a Qt signal, so
this module stays importable without Qt.

## Worth knowing

- **Setting a value it already holds notifies nobody**, or a repaint triggers
  another repaint. `hover_at_screen` is the sharp case: it runs on every
  mouse-move, and the listener repaints both panels.
- **`pump_source` must run on the main thread.** Ingesting rebuilds meshes and
  renders; everything a worker does stops at the queue it drains.
- **Order matters in `set_focus`**: the camera flight is planned before the
  follow lock is set, because following snaps the camera onto the aircraft and a
  flight planned from there has nowhere to go.
- Formatting lives here rather than in the widgets so it is tested without a
  display. `telemetry_rows` and `roster_rows` always return the full field set,
  with placeholders — a panel whose rows appear and disappear has to be re-read
  from the top every time.
