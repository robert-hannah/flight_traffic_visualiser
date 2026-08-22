# ui

The Qt shell. **No VTK or PyVista imports except `QtInteractor` itself.**
QWidgets, not QML — `pyvistaqt` cannot host a `QQuickVTKItem`, and with no
animation wanted QML buys nothing.

| Module | Contains |
|---|---|
| `main_window.py` | Layout, docks, keyboard, and the wiring from panel signals to commands |
| `theme.py` | The palette, the one application stylesheet, `apply_base_style` |
| `panels/traffic_panel.py` | Left dock: aircraft list and layer toggles |
| `panels/telemetry_panel.py` | Right dock: view switch, source switch, telemetry |
| `panels/side_panel.py` | Captioned-section container both docks are built from |
| `panels/hover_card.py` | The summary that follows the cursor over the render view |
| `panels/aircraft_list.py`, `layer_toggles.py`, `pill_switch.py`, `readout_bar.py`, `telemetry_view.py` | The individual widgets |

## The pattern every panel follows

**Read state to display it; emit a signal to ask for a change.** A panel never
calls a command itself — `main_window` turns each ask into a command, so every
route into the application converges in one place.

**Reflecting state into a widget must be silent.** Use `clicked` rather than
`toggled`/`stateChanged`, and guard programmatic selection, or a widget re-issues
the command it was just told about and loops. Every widget here does this; copy
it when adding one.

**A widget's identity is not its caption.** `layer_toggles.LAYERS` pairs a `name`
the command layer routes on with a `caption` the checkbox displays. Editing the
caption to read better is safe; editing the name silently breaks the routing.
The one exception to the pattern is `HoverCard`, which reads no state and emits
nothing — the window pushes content into it. It is display, not a control.

## The hover card

A `Qt.ToolTip` top-level window, not a child of the render view. The render view
is a native GL surface and ordinary child widgets are not reliably composited
over one — it looks right on the machine it was written on and wrong elsewhere.
Being a tool window also makes it click-through, so it never gets between the
cursor and the aircraft under it, and it has to be hidden explicitly on close
because it outlives its parent in the window-system sense.

`eventFilter` consumes the wheel but **passes mouse moves on** — the camera
controller drags on the same events, and swallowing them stops the view moving.
Qt gives logical points from the top of the widget; picking wants device pixels
from the bottom. `_device_pixels` converts. On a 1× display only the flip shows,
which is how that stays hidden until someone runs it on a scaled screen.

## Theming

`theme.py` is the only place a colour is written down. Widgets declare *what they
are* — `objectName`, or `role` properties — and the single application stylesheet
decides how that looks. Three tests enforce it: no colour literals in any UI
module, no `setStyleSheet` outside the theme, and the accent must equal the
traffic symbol colour.

Order is **Fusion → palette → stylesheet**. The palette covers the widgets nobody
remembers to style; the stylesheet is decoration on a working base, never a
replacement for one.

Outstanding: fonts should be bundled with `QFontDatabase.addApplicationFont` for
an airgapped target. The stacks currently fall back to whatever the platform has.
