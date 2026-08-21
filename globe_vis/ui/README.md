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
| `panels/aircraft_list.py`, `layer_toggles.py`, `pill_switch.py`, `readout_bar.py`, `telemetry_view.py` | The individual widgets |

## The pattern every panel follows

**Read state to display it; emit a signal to ask for a change.** A panel never
calls a command itself — `main_window` turns each ask into a command, so every
route into the application converges in one place.

**Reflecting state into a widget must be silent.** Use `clicked` rather than
`toggled`/`stateChanged`, and guard programmatic selection, or a widget re-issues
the command it was just told about and loops. Every widget here does this; copy
it when adding one.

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
