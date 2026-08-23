# ui

The Qt shell. **No VTK or PyVista imports except `QtInteractor` itself.**
QWidgets, not QML — `pyvistaqt` cannot host a `QQuickVTKItem`, and with no
animation wanted QML buys nothing.

| Module | Contains |
|---|---|
| `main_window.py` | Tabs, docks, keyboard, and the wiring from panel signals to commands |
| `theme.py` | The palette, the one application stylesheet, `apply_base_style` |
| `pages/data_page.py` | The DATA tab: `PANELS`, the whole grid in one tuple |
| `pages/blank_panel.py` | `BlankPanel` — a captioned region with nothing in it yet |
| `panels/traffic_panel.py` | Left dock: aircraft list and layer toggles |
| `panels/telemetry_panel.py` | Right dock: view switch, source switch, telemetry |
| `panels/side_panel.py` | Captioned-section container both docks are built from |
| `panels/hover_card.py` | The summary that follows the cursor over the render view |
| `panels/aircraft_list.py`, `layer_toggles.py`, `pill_switch.py`, `readout_bar.py`, `telemetry_view.py` | The individual widgets |

`instruments/` is an **empty package** reserved for the QPainter dials of
`plan.md` step 11b. Nothing imports it. Delete it if that step is not happening.

## Pages

Two tabs. **GLOBE** is the render view between its two readout bars; **DATA** is
a grid of empty regions for figures that do not belong over the map. Call
`show_page(page)` to switch; `pages` is the stack, `tab_bar` selects it.

**Not a QTabWidget.** That keeps its bar inside the central area, and a
QMainWindow's central area sits *between* the docks — so the bar would start
right of the left dock on GLOBE and jump to the window edge on DATA, where the
docks are hidden. The bar lives in the menu-widget slot instead, which spans the
whole window above the dock areas, with a plain `QStackedWidget` in the centre.
A gui test asserts the bar lands in the same place on both pages.

The docks are hidden on the DATA tab. They list aircraft and toggle map layers,
so beside another page they would be chrome for something not on screen. The
hover card goes with them — it is a top-level window, so nothing hides it just
because the page it belongs to stopped being visible.

`DataPage` reads no state and is not notified of anything; it is a layout whose
regions are blank. `PANELS` in `data_page.py` is the entire arrangement, so
adding or resizing a region is one line there. `test_data_page.py` checks that
spec headlessly — overlapping spans would silently stack widgets, a hole would
read as a rendering fault, and a row missing from `ROW_STRETCH` would collapse.
The gui suite then measures the real geometry, because a minimum size can undo
what a span asked for.

**Fill a region through `BlankPanel.body`**, a widget rather than a bare layout —
content needs something to parent to, and an empty layout reports a maximum
height of zero, so it cannot take the space its stretch factor asks for and the
caption drifts to the middle of the box.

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
decides how that looks. `test_theme.py` enforces it: no colour literal in any UI
module, no `setStyleSheet` outside the theme, every token a colour the stylesheet
actually uses, and the accent equal to the traffic symbol colour. The first two
run per module, so a new widget is covered the moment it is added.

**The accent is not decoration.** Amber means "this is the focused aircraft", so
nothing else may claim it — which is why the selected tab is carried by a raised
surface and full-strength text instead.

Order is **Fusion → palette → stylesheet**. The palette covers the widgets nobody
remembers to style; the stylesheet is decoration on a working base, never a
replacement for one.

Outstanding: fonts should be bundled with `QFontDatabase.addApplicationFont` for
an airgapped target. The stacks currently fall back to whatever the platform has.
