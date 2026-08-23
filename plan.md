# Globe Visualiser — Architecture & Implementation Plan

Companion document for a Claude Code session. Describes an existing PyVista/VTK
globe renderer and the plan to extend it into a multi-camera commercial-airliner
monitoring tool with a Qt UI.

**Read the "Invariants" section before writing any code.** Several of them are
non-obvious and expensive to retrofit.

---

## Status — read this before the rest

This is the original design document. It is **kept as the record of why things
are the way they are, not as a description of the code today.** Section 1 in
particular describes a starting point that no longer exists.

- **Built:** steps 1–8, 10, 11 and 11a, plus a good deal that was never in the
  plan: click-to-select, camera flights, the source switch, a one-degree minor
  graticule, a hover card summarising the aircraft under the cursor, a
  configurable redraw rate (`--fps`), every feed running in parallel with a
  MERGED view over them, and a second **DATA** tab of blank regions.
- **Dropped:** step 9 (glTF models — the ADS-B→attitude half of it *is* built),
  and steps 12 and 13 (haze and the atmosphere shell), after the flat sky colour
  made a dome unnecessary.
- **Remaining:** step 11b, the QPainter instruments, which was always optional.
  `globe_vis/ui/instruments/` is the empty package reserved for it, and the DATA
  tab is the obvious place to put them.

Two conventions settled after this document was written, both of which contradict
nothing here but are not mentioned either:

- **Timestamps are integer milliseconds since the Unix epoch** (`time_ms`), and
  every source converts to that scale before handing a report over. Durations
  stay SI seconds (`_s`). See `globe_vis/data/README.md` → *Time*.
- **Packaging is `setup.py` + `setup.cfg`**, not `pyproject.toml`; the pytest
  configuration lives in the latter.

Where the code deliberately departs from the plan, the section here carries a
`CORRECTED` or `CHANGED` block saying so — §4.1 on sharing a vtkCamera, §4.2 on
NED replacing ENU, §4.7 on overlay compositing. **The single biggest one: the
local frame is NED, not ENU, so altitude is negative z.** Anywhere below that
says ENU, read NED.

---

## 1. What exists today

Two files, both working:

| File | Contents |
|---|---|
| `build_globe.py` | `geodetic_to_ecef()`, `build_wgs84_globe()` — textured WGS84 ellipsoid as a `StructuredGrid`, 181×361 (1° spacing) |
| `globe_controls.py` | `FadedGraticule`, `GlobeCameraState`, `GlobeCameraController` — constrained maps-style orbit camera with a limb-faded lat/lon graticule |

### Scene units

**1.0 scene unit = WGS84 semi-major axis = 6,378,137 m.** Everything on the globe
layer is in these units. This is deliberate — it keeps the depth buffer usable —
and it is not changing.

### Key existing design decisions worth preserving

- **Camera parameterised as (lat, lon, altitude)**, not as a position vector.
  Makes constraints trivial (latitude clamp is one line) and makes accumulated
  roll impossible, because `up` is rederived from the world spin axis every
  frame rather than integrated from mouse deltas.
- **Controller outranks the interactor style rather than replacing it.**
  Observers registered at priority 10.0; each handler calls `_abort()` to set the
  command abort flag so the event never reaches VTK's trackball style at priority
  0.0. This survives PyVista swapping styles during `show()`.
- **Graticule is one `PolyData` with many polylines**, one actor, one draw call —
  not one actor per line. Per-point `rgba` array is rewritten each frame for the
  limb fade. **This pattern gets reused for trails and every other line element.**
- **Depth offset via `SetRelativeCoincidentTopologyLineOffsetParameters`**, which
  shifts lines toward the viewer in depth only, leaving geometry on the
  ellipsoid. Scale-free, unlike a radial offset.

### Known defects in the current code

1. **Graticule fade is silently broken at altitude.** `LIMB_FADE_WIDTH = 0.035`
   is a constant in units of cosine. At 10 km altitude the entire visible cap
   spans a cosine range of only `1 - 1/d` = 1.566e-3, so the ramp maxes out at
   ~4.5% of `base_alpha` and the lines effectively vanish. Fix in §6, Step 1.
2. **`_OWNED_EVENTS`** is assigned in `__init__` and never used.
3. **`_wire_key_bindings`** is defined and never called.
4. **Module docstring is stale.** It says the interactor is "stripped before
   wiring" and that observers "hang off the style object". The implementation
   does neither — it outranks and aborts. The `_take_exclusive_control`
   docstring is the accurate one; the module docstring must be reconciled to
   match it.

---

## 2. Target capability

Monitor commercial airliners over a textured globe, with three camera modes:

| Mode | Description |
|---|---|
| **Global** | Existing orbit camera. Whole-earth situational picture, trails visible. |
| **Oblique** | Orbits a focus aircraft (azimuth / elevation / range). Zoomable to airframe scale. |
| **Pilot FoV** | From the focus aircraft's cockpit, looking out to the horizon. |

Nominal flight altitude **10 km**. UI panels left and right of the render view.
Must run fully **airgapped**.

---

## 3. The numbers that drive the design

At 10 km altitude, in scene units:

| Quantity | Value |
|---|---|
| Altitude | 1.568e-3 radii |
| Distance from centre `d` | 1.001568 |
| Horizon distance `sqrt(d²-1)` | 0.05588 radii = **356 km** |
| Horizon depression / cap angular radius `acos(1/d)` | **3.21°** |
| Horizon ring circumference | ~2243 km |

Float32 quantisation (VTK uploads vertex positions as float32 regardless of input
dtype — this is the constraint everything else bends around):

| Coordinate magnitude | ULP |
|---|---|
| 1.0 (globe scene units) | **0.76 m** |
| 5e4 m (50 km in ENU metres) | ~4 mm |
| 5e5 m (500 km in ENU metres) | ~3 cm |

**Consequence:** 0.76 m quantisation is invisible on the globe (0.13 px at nadir
at 900 px / 30° FOV) but catastrophic for airframes — an A320 is 37.6 m long, so
~49 quantisation steps across the whole fuselage. Winglets and nacelles collapse
into blocks. **This is why aircraft geometry cannot live in scene units.**

Depth buffer: a 24-bit buffer gives out somewhere around a near/far ratio of 1e5.
Airframe detail wants near ≈ 0.3 m; the horizon wants far ≈ 890 km. Ratio 3e6.
**This is why there are two render layers.**

---

## 4. Architecture

### 4.1 Two render layers

`renderWindow.SetNumberOfLayers(2)`. Each layer clears depth but not colour, so
they composite.

| Layer | Contents | Units | Near | Far |
|---|---|---|---|---|
| 0 | Globe, graticule, trails, atmosphere shell, distant traffic glyphs | radii | from altitude (existing `_apply_to_camera` logic) | from horizon distance |
| 1 | Focus airframe, nearby traffic (< ~50 km) | ENU metres | see below | see below |

Layer 1 clip range is driven **per camera mode**:

- **Oblique:** `near = range/1000`, `far = range*20`. Ratio pinned at 2e4 at any
  zoom level. Same adaptive-clipping idea as the existing altitude-driven logic,
  different driving parameter.
- **Pilot FoV:** if no cockpit interior geometry, nearest thing is a wingtip at
  ~2 m; `near = 1.0 m`, `far = 50 km` gives ratio 5e4 — comfortable. If cockpit
  interior is ever modelled, `near` drops to ~0.5 m and the ratio hits 1e5,
  which is at the edge and will z-fight on co-planar surfaces.

Traffic beyond ~50 km goes on layer 0 as simple glyphs. It is a few pixels at
that distance.

Both layers are driven from **one logical camera pose**. A single function takes
(aircraft ECEF pose, camera mode, mode params) and emits camera parameters for
each layer. Roughly 20 lines.

> **CORRECTED in Step 4.** An earlier draft of this section said layer 1's
> renderer *shares* the active camera. It cannot, for two independent reasons:
> the layers have different world frames, so one pose is a different position
> vector in each; and a `vtkCamera` carries a single clipping range, which is the
> very thing the split exists to make different. Each layer gets its own
> `vtkCamera`, both written from one derived pose in `cameras/derive.py`. The
> projections agree because position, orientation and view angle describe the
> same physical camera — only the coordinates differ.

### 4.2 ENU frame for layer 1

> **CHANGED in Step 5: the local frame is NED, not ENU**, throughout the
> application. Aircraft attitude is *defined* in North-East-Down — heading about
> down, pitch about east, roll about the nose — so in NED a level northbound
> aircraft is the identity rotation and there is nothing to reconcile at the
> boundary. Under ENU every placement carried a fixed axis permutation whose only
> job was to undo the mismatch. Everything below reads the same with the frame
> renamed, **except that altitude is now negative z**.

A renderer has **exactly one world frame**. You cannot give each aircraft its own
world origin in the same layer. What you have is:

- One ENU world frame for layer 1, origin at the focus aircraft's position at the
  time of the last rebase.
- Every aircraft actor has its own body→world transform into that frame.

**Rebase on focus change only. Not per frame, not on a distance threshold.**

The camera follows the focus aircraft by moving the *camera*, not the origin. The
aircraft can fly 500 km from the origin with the camera glued to it throughout.
Precision is unaffected because VTK composes `view × model` in double precision
and only downcasts the product — and the translation in that product is the
*camera-to-aircraft* offset (a few hundred metres), not the aircraft-to-origin
offset. The large numbers cancel before the downcast.

The ENU basis **rotates** as the origin moves over the ellipsoid, so a rebase is:

```
p_enu = R_enu(O).T @ (p_ecef - O_ecef)
```

not just a translation.

The reason to have a local ENU frame at all is that orbit maths is natural in it:
`up` is local vertical, elevation is from local horizontal, and roll cannot
accumulate because `up` is rederived each frame. Same trick as
`GlobeCameraState`, different centre.

### 4.3 Aircraft placement

**Aircraft geometry stays in body-frame metres (magnitude ~20). The actor
transform does the ECEF/ENU placement.** This is relative-to-eye rendering for
free — you get it purely by not baking placement into vertex data.

**Never do `points * scale + offset` in numpy and hand VTK the result.**

### 4.4 Camera refactor

`GlobeCameraState` is "orbit the origin, up = spin axis, look at centre". The
oblique view is the same thing with the centre moved to the aircraft and up taken
from the local ellipsoid normal. **Generalise to "orbit a point in a specified
local frame"** and the existing globe camera becomes the special case where the
point is (0,0,0) and the frame is ECEF. One controller, two configurations.

Pilot FoV is a genuinely different parameterisation and gets written fresh:
position from (lat, lon, alt), orientation from aircraft heading/pitch/roll
composed with a pilot look az/el offset in body frame. The look-offset-in-body-
frame structure is what you want anyway for modelling head position or a sensor
field of regard later.

### 4.5 Trails and line elements

Trails only matter in the global view, so they go on **layer 0 in scene units** —
no ENU, no third layer, and rebasing never invalidates them.

`geodetic_to_ecef_radii` gives the points; the `build_graticule` one-mesh-many-
polylines pattern gives the structure; per-point RGBA gives the tail fade.
Quantisation at 0.76 m is far below a pixel from orbit.

ADS-B arrives at ~1 Hz, so **rebuild the whole `PolyData` on each update**. A few
hundred aircraft × 200 points is ~60k vertices — numpy assembles that in a
millisecond or two. Ring buffers with fixed connectivity are the "proper" answer
and are not worth it at this rate.

Same pattern for velocity vectors, altitude drop-lines, range rings. **Text is
the exception** — labels want `vtkBillboardTextActor3D` so they stay screen-
aligned and constant-size.

### 4.6 UI

**PySide6 + `pyvistaqt.QtInteractor`.** `QtInteractor` is a `QWidget`; drop it in a
`QHBoxLayout` with `QDockWidget` panels either side.

**PyVista's in-render widgets are ruled out.** `add_slider_widget`,
`add_checkbox_button_widget` etc. are `vtkAbstractWidget` subclasses registering
observers at priority ~0.0. `GlobeCameraController` registers at 10.0 and aborts
**unconditionally** — including in `_on_mouse_move`, before the `_is_dragging`
check. Any widget added will render and do nothing.

Plumbing notes:

- The camera controller **ports essentially unchanged**.
  `QVTKRenderWindowInteractor` translates Qt mouse events into VTK events on an
  internal `vtkGenericRenderWindowInteractor`, so priority observers, the abort
  flag and `GetEventPosition()` all behave identically. Verify
  `plotter.iren.interactor` resolves the same way under `QtInteractor` and adjust
  the one accessor if not.
- **Stop calling `plotter.show()`.** The widget appears when the Qt window does;
  the Qt event loop replaces VTK's.
- **Keyboard moves to Qt.** `QAction` / `QShortcut` at main-window level so keys
  work regardless of focused pane. This deletes the `_wire_key_bindings` problem
  rather than solving it.
- **Command layer between UI and VTK.** Panels call `app.set_focus(icao)`,
  `app.set_camera_mode(Mode.OBLIQUE)`, `app.toggle_graticule(True)` — never touch
  actors or the camera directly. Lets the whole thing be driven headless in
  tests, and keeps "what happens on focus change" in one place instead of smeared
  across button callbacks.
- **`QDockWidget`, not fixed layout children** — tear-off, resize and show/hide
  for free, and the panels want hiding in pilot view.

### 4.7 Visual styling

Target aesthetic is defence-C2: near-black surfaces, hairline borders, a single
accent colour used sparingly for live data, dense small type, the render view as
the hero with chrome pushed to the edges. **Static look only — animations,
transitions and glow effects are explicitly not wanted.** This matters, because
almost everything hard about Qt styling is in the motion, and none of it applies.

**Stack: Fusion style + dark `QPalette` as the base, QSS for targeted overrides
only, `QPainter` for bespoke instruments.**

```python
app.setStyle("Fusion")   # before any widgets exist
```

Fusion is Qt's built-in cross-platform style engine. A dark palette on it themes
*every* widget consistently — scrollbars, tooltips, headers, dock separators,
all the ones you would otherwise forget.

**Why not QSS-first.** A QSS rule on a widget disables native painting for the
parts it touches and you inherit responsibility for the rest. Style a
`QComboBox` and you now own the dropdown arrow, the popup frame and the item
delegate; miss one and the widget looks broken on exactly one platform.
Fusion-first makes QSS decoration on a working base rather than a replacement for
one.

Division of labour:

| Want | How |
|---|---|
| Dark palette, flat surfaces, accent colour | `QPalette` on Fusion |
| Border radius, padding, hairline borders | QSS |
| Hover / pressed / checked states | QSS pseudo-states |
| Custom fonts | `QFontDatabase.addApplicationFont` |
| Dock titlebars, tab bars, table headers | QSS (fiddly but doable) |
| Gauges, tapes, compass rose, track symbology | **`QPainter` subclass with a custom `paintEvent`** |

That last row is separate work from theming and should be budgeted separately.
Anything aviation-shaped — attitude indicator, altitude tape, track symbols in
the aircraft list — is a `QWidget` with a custom `paintEvent`. QPainter is fast
and capable; torturing stylesheets into those shapes is not.

**`pyqtdarktheme`** is a reasonable starting point rather than hand-building the
palette (pip wheel, pure Python, PySide6-compatible, airgap-friendly). Apply it,
then override.

**QML is ruled out for the shell.** VTK-in-QML means `QQuickVTKItem`, which is
newer, thinly documented, and **not supported by pyvistaqt** — adopting it means
dropping the wrapper and hand-rolling the integration, including the interactor
plumbing `GlobeCameraController` depends on. Since no animation is wanted, it
buys nothing. If animated overlays are ever needed, embed a `QQuickWidget` as a
single panel inside the QWidget shell; do not rewrite the render path.

**Translucent overlay panels over the render view** (Lattice-style floating
chrome, as an alternative to edge docks) should work: `QtInteractor` is built on
`QVTKOpenGLNativeWidget`, a `QOpenGLWidget` subclass, and modern `QOpenGLWidget`
composes correctly with sibling widgets drawn on top. This is the one item here
that is driver-dependent — **test it in Step 2, not later.** If it flickers
during a drag, fall back to `QDockWidget` at the edges; that is an hour lost, not
a week.

> **VERIFIED in Step 2 (macOS, Metal):** a translucent `QFrame` over the
> interactor composites cleanly with no flicker or tearing during a continuous
> drag. Floating chrome is available if wanted. The probe panel has been removed
> now the question is answered.

### 4.8 Sky and haze

**Aerial perspective is the higher-value item and is much cheaper.** What makes a
scene look flat is not the sky dome — it is terrain 350 km away rendered at the
same contrast and saturation as terrain 10 km below. Compute a per-vertex haze
factor from distance and blend toward the horizon colour. CPU-side each frame,
using exactly the pattern `FadedGraticule.update_for_camera` already uses: one
dot product against cached directions, rewrite an RGBA array. No shader.

**Atmosphere shell** (do after haze): a sphere at R+80 km with a fragment shader
that computes the view ray's path length through the atmosphere (two ray-sphere
intersections, closed form) and maps it through exponential extinction to a
Rayleigh-blue tint. Path length grows toward the horizon so the horizon band
brightens on its own — **no sun direction needed anywhere**. ~30 lines of GLSL
via `vtkShaderProperty.AddFragmentShaderReplacement`. The same shell gives limb
glow when the global camera pulls out, so one artefact serves all three cameras.

A ground-level HDRI via `set_environment_texture` is **not** a shortcut here — at
10 km you are above ~75% of the atmosphere's mass, so the zenith is much darker
and the horizon band brighter and thinner than any ground-level capture. It will
read as wrong immediately.

### 4.9 Aircraft models

**Do not chase per-registration accuracy.** Map ICAO type designator to a size
class (regional jet, narrowbody twin, widebody twin, widebody quad, turboprop)
and scale each class model by published length and span for the specific type.
Five or six models cover essentially all commercial traffic. Adding specific
models later is then a lookup-table change, not a refactor.

**glTF** is the right format — VTK 9 reads it natively, PBR materials come along,
and it is what free model sources publish. `plotter.import_gltf()` exists in
PyVista, but with layered renderers the imported actors need reparenting onto
layer 1.

Orientation from ADS-B (all approximations, all far better than a level aircraft
pointing along track):

- heading ← ground track (ignoring crab)
- pitch ← `asin(vertical_rate / true_airspeed)`
- roll ← turn rate via the coordinated-turn relation `tan(φ) = ω·v/g`

---

## 5. Engineering standards

**These apply from the first commit.** Retrofitting structure onto a working
monolith is the expensive version of this.

### 5.1 Package layout

One responsibility per module. Nothing here is speculative — every module maps to
a concrete thing already described in §4.

```
globe_vis/
├── geodesy/              # pure maths. numpy only. no VTK, no Qt.
│   ├── wgs84.py          #   constants, geodetic<->ECEF
│   ├── frames.py         #   ENU basis construction, rebase transform
│   └── horizon.py        #   horizon distance/angle, visible-cap maths
├── data/                 # pure data. numpy only. no VTK, no Qt.
│   ├── track.py          #   Track dataclass, position history buffer
│   ├── sources.py        #   ingest Protocol + live / replay / synthetic impls
│   └── pose.py           #   ADS-B -> heading/pitch/roll (§4.9)
├── scene/                # VTK / PyVista. no Qt.
│   ├── layers.py         #   two-layer setup, per-layer clip ranges (§4.1)
│   ├── globe.py          #   build_wgs84_globe
│   ├── graticule.py      #   FadedGraticule
│   ├── trails.py         #   polyline trail mesh (§4.5)
│   ├── aircraft.py       #   actor creation, transform placement (§4.3)
│   ├── models.py         #   ICAO type -> size class -> glTF registry (§4.9)
│   └── atmosphere.py     #   shell + shader (§4.8)
├── cameras/              # camera state and interaction
│   ├── state.py          #   GlobeCameraState and friends
│   ├── orbit.py          #   generalised orbit: global + oblique (§4.4)
│   ├── cockpit.py        #   pilot FoV
│   └── controller.py     #   interactor ownership, event handling
├── app/
│   └── state.py          #   AppState + command methods (§4.6)
└── ui/                   # Qt. no VTK imports except QtInteractor itself.
    ├── main_window.py
    ├── theme.py          #   Fusion palette + QSS (§4.7)
    ├── panels/
    └── instruments/      #   QPainter widgets (§4.7)
```

**Dependency direction is one-way and enforced by review:**

```
geodesy  <--  scene  <--  app  -->  ui
data     <-------------'
```

- `geodesy` and `data` import nothing but numpy and the stdlib.
- `scene` and `cameras` may import `geodesy` and `data`. Never `app` or `ui`.
- `ui` talks to `scene` **only** through `app.state` command methods, never
  directly to actors or the camera. This is the §4.6 command layer, restated as a
  structural rule.

The payoff is testability: `geodesy` and `data` are unit-testable with no display
and no VTK, which is most of the maths that can actually be wrong.

### 5.2 Interfaces

- **Type hints on every public function and every dataclass field.**
  `from __future__ import annotations` at the top of each module (the existing
  `globe_controls.py` already does this).
- **Units in identifier names, always.** `_m`, `_km`, `_rad`, `_deg`, `_radii`,
  `_px`. The existing code is rigorous about this (`altitude_radii`,
  `latitude_rad`, `_drag_anchor_px`) and it is the single highest-value
  convention in the codebase given how many coordinate systems are in play.
  **Maintain it without exception.**
- **Array shapes go in the docstring**, since hints cannot express them. Use
  `numpy.typing.NDArray[np.float64]` for the type and state `(N, 3)` in the text.
- **`@dataclass` for state**, not loose attributes. `GlobeCameraState` is the
  model to follow — it exists so constraints are one-liners.
- **`typing.Protocol` for seams that will genuinely flex**, not ABCs — structural
  typing avoids inheritance coupling. Exactly three seams warrant this:

  | Seam | Why it will flex |
  |---|---|
  | `TrackSource` | live ADS-B / file replay / synthetic. **Replay is not optional — an airgapped dev machine has no live feed.** |
  | `CameraMode` | three implementations exist by Step 6 |
  | `ModelProvider` | placeholder geometry in Step 7, glTF in Step 9 |

### 5.3 Docstrings and comments

**The existing code already has a house style. Match it.** `FadedGraticule` and
`GlobeCameraController` use uppercase rubrics — `WHY NOT JUST RELY ON DEPTH
TESTING`, `THE VISIBILITY TEST`, `WHEN TO USE`, `TRADE-OFF WORTH KNOWING` — to
separate the what from the why. That is the target for all new code.

Rules:

- Every module, class and public function gets a docstring covering **what it
  does and why it is done that way**. The "why" is the part that matters; the
  "what" is usually visible from the signature.
- **Every magic number carries its derivation or its source.** `-8.0` for the
  polygon offset, `0.05` for the limb fade fraction, `range/1000` for the near
  plane — each of these is a tuned value and a future reader cannot re-derive it
  from the code alone.
- **Comment the why, not the what.** `# clamp latitude` is noise;
  `# the clamp is never consulted if the trackball style also handles this
  event` is the comment that saves someone an afternoon.
- Where a design decision was made against an obvious alternative, **record the
  rejected alternative and the reason.** The `WHY NOT SetInteractorStyle` block
  in the current code is the exemplar.
- Anything on the §7 invariants list gets a comment at the point where violating
  it would be easy.

### 5.4 Where *not* to abstract

Spreading functionality out has a failure mode, and it is worth naming so the
guidance above does not get over-applied:

- **One implementation means a concrete class, not an interface.** Add the
  Protocol when the second implementation actually arrives. The three seams in
  §5.2 are listed because each provably reaches two implementations inside this
  plan.
- **Do not abstract over VTK.** A wrapper layer over actors and mappers ends up
  being a worse VTK with fewer docs. `scene/` modules call VTK directly.
- **No config framework.** Module-level constants with a comment are correct at
  this size, as the current code demonstrates.
- **No plugin/registry machinery for three camera modes.** A dict and a Protocol
  is the whole thing.
- **Small modules, not uniformly small functions.** `_apply_to_camera` is a
  coherent unit of work; splitting it into six helpers would obscure the fact
  that it is *the single point where the vtkCamera is written*, which is the
  property that makes the camera easy to reason about.

Rough smell threshold: a module past ~300 lines probably holds two
responsibilities. Treat it as a prompt to look, not a rule to obey.

## 6. Implementation steps

Ordered so each step is verifiable before the next depends on it.

### Step 1 — Housekeeping and scaffolding *(~1.5 hours)*

Create the §5.1 package skeleton and move the two existing files into it:
`build_wgs84_globe` → `scene/globe.py`, `FadedGraticule` → `scene/graticule.py`,
the camera classes → `cameras/state.py` and `cameras/controller.py`, and the WGS84
constants plus `geodetic_to_ecef` → `geodesy/wgs84.py` (deduplicating the copy
that currently exists in both files). Empty packages for the rest.

Do the move now. It is twenty minutes on two files and an afternoon once there
are twelve.

Then:
- Fix the graticule fade: replace the constant `LIMB_FADE_WIDTH` with a fraction
  of the visible cap. In `update_for_camera`:
  ```python
  horizon_cosine = 1.0 / distance_from_centre
  fade_width = LIMB_FADE_FRACTION * (1.0 - horizon_cosine)
  fade = np.clip((facing - horizon_cosine) / fade_width, 0.0, 1.0)
  ```
  `LIMB_FADE_FRACTION = 0.05` reproduces the current look at the default 3.0-radii
  altitude and now works at every altitude.
- Delete unused `_OWNED_EVENTS`.
- Either call `_wire_key_bindings` or delete it (Step 2 makes it redundant —
  prefer deleting).
- Reconcile the module docstring with `_take_exclusive_control`'s docstring.

Do this first purely so the graticule is visible while debugging camera poses.

### Step 2 — Qt shell *(~1 day)*

`pip install PySide6 pyvistaqt`. Main window, `QtInteractor` in the centre,
`QDockWidget` stubs left and right. Port `GlobeCameraController` onto the Qt
interactor; move `q`/`Escape` to `QAction`. Drop `plotter.show()`.

Set `app.setStyle("Fusion")` now, before any widgets exist — it is one line here
and a scattering of surprises if added later.

Build this **before** the layered renderers — retrofitting a Qt event loop under
a working VTK app is worse than starting with it.

**Verify:**

1. Existing globe + graticule + orbit controls behave exactly as before, inside a
   Qt window.
2. **Overlay compositing.** Put a semi-transparent `QFrame` over the interactor
   and confirm it repaints cleanly during a continuous camera drag. This is the
   one driver-dependent item in §4.7 and it decides whether the panels can float
   over the render view or must sit in edge docks. Resolve it here, not in
   Step 11.

### Step 3 — Command / state layer *(~0.5 day)*

`AppState` holding focus ICAO, camera mode, layer toggles. Command methods as in
§4.6. No VTK calls from panel callbacks from here on.

### Step 4 — Two-layer renderer + dual camera derivation *(~1 day)*

`SetNumberOfLayers(2)`, layer 1 renderer sharing the active camera, per-layer clip
range logic, the single pose→two-cameras function.

**Verify:** a placeholder cube on layer 1 at a known ENU offset draws in the right
screen position and does not z-fight with the globe at any zoom.

### Step 5 — ENU frame + rebase *(~0.5 day)*

`R_enu(O)` construction, `rebase(new_origin_ecef)` regenerating all actor
transforms, triggered on focus change only.

**Verify:** switching focus between two placeholder aircraft leaves both in the
correct relative position.

### Step 6 — Camera modes *(~1.5 days)*

Generalise the orbit camera to arbitrary centre + frame (global view becomes the
degenerate case). Add oblique mode. Write pilot FoV fresh with body-frame look
offset. Use a flat background colour throughout — verify geometry in isolation
before adding any sky.

### Step 7 — Aircraft placement *(~0.5 day)*

Body-frame-metres geometry, actor transforms for placement, still with placeholder
geometry. Confirm no vertex array anywhere contains a world position.

### Step 8 — Threaded ingest *(~0.5 day)*

**VTK rendering must happen on the thread owning the GL context — the Qt main
thread. Calling `render()` from a worker is a hard crash, not an exception.**

Ingest on a `QThread` writing into a thread-safe deque; a `QTimer` on the main
thread drains it at 10–20 Hz, updates actor transforms, calls render once. Also
decouples frame rate from the 1 Hz data rate, which you want anyway.

### Step 9 — Models and pose *(~1.5 days)*

Type→class registry, glTF loading with reparenting onto layer 1, ADS-B→pose per
§4.9.

### Step 10 — Trails *(~0.5 day)*

Layer 0, scene units, one `PolyData`, per-point RGBA fade, full rebuild per
update.

### Step 11 — Panels *(~1–2 days)*

Aircraft list, telemetry readout, layer toggles, camera mode selector. All via the
command layer. Unstyled beyond the Fusion base — get the behaviour right first.

### Step 11a — Theming *(~0.5–1 day)*

Dark palette on Fusion (`pyqtdarktheme` as a base, then override), QSS for
hairline borders, padding and accent colour, bundled fonts loaded at startup.
Per §4.7.

### Step 11b — Instrument widgets *(~0.5–1 day each, optional)*

`QPainter` subclasses for attitude indicator, altitude tape, track symbology —
whichever are actually wanted. This is what makes the UI look purpose-built
rather than themed, and it is independent of everything else, so it can be
deferred indefinitely without blocking.

### Step 12 — Aerial perspective haze *(~0.5 day)*

Per-vertex distance-based blend toward horizon colour on the globe mesh.

### Step 13 — Atmosphere shell *(~1.5–2 days)*

Fragment shader per §4.8. VTK's string-substitution shader API is unforgiving and
the docs are thin — budget debugging time.

---

## 7. Invariants

Things that will silently produce wrong output or hard crashes if violated.

1. **Never bake world position into vertex arrays.** All placement via actor
   transforms. Violating this reintroduces the float32 quantisation problem the
   whole architecture exists to avoid.
2. **Layer 1 is drawn unconditionally over layer 0.** Valid *only* because
   everything on layer 1 is airborne and everything on layer 0 is ground or sky,
   so airborne is always nearer. **This breaks the day terrain elevation is added
   and a mountain can occlude an aircraft.** Comment it at the layer setup.
3. **Import PySide6 before PyVista or VTK.** VTK's Qt detection picks whichever
   binding is already imported. Two Qt libraries in one process crashes in ways
   that look like nothing. If `PyQt5` or `PyQt6` is lurking as a transitive
   dependency, uninstall it.
4. **Render only on the Qt main thread.**
5. **Do not call PyVista camera helpers after the controller is constructed** —
   `enable_trackball_style`, `view_isometric` and friends will either be
   overridden on the next render or fight it.
6. **The ENU basis rotates with origin latitude/longitude.** A rebase is a
   rotation *and* a translation.
7. **Rebase on focus change only.**
8. **`ui/` never imports VTK or PyVista**, except the `QtInteractor` widget
   itself. `scene/` and `cameras/` never import `ui/` or `app/`. Dependency
   direction per §5.1 — the moment a panel callback touches an actor directly,
   the headless-test path is gone.

---

## 8. Environment

Airgapped. Everything is a pip-installable wheel with bundled binaries — no
system Qt, no compiler, no separate SDK.

On a connected machine matching the target platform and Python version exactly:

```bash
pip download PySide6 pyvistaqt pyvista vtk numpy --dest ./wheels \
    --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.11
```

Transfer, then:

```bash
pip install --no-index --find-links ./wheels PySide6 pyvistaqt pyvista vtk numpy
```

Wheels are platform- and Python-version-specific; mismatched `--platform` or
`--python-version` produces wheels that will not install. Download the whole
dependency set in one go so transitive gaps surface on the connected side.

The PySide6 wheel is a few hundred MB, most of which is a bundled Chromium for
`QtWebEngine`. Irrelevant if the transfer path is a USB stick; worth knowing if
it is a review queue with a size limit.

**No network calls at runtime.** Qt is a desktop toolkit; the widgets, layouts,
docks and event loop touch no network. Networking lives in modules you would have
to explicitly import — `QtNetwork`, `QtWebEngine`, `QtWebSockets`. `QtWebEngine`
ships inside the PySide6 wheel rather than as a separate package, so it cannot be
omitted at install time — but it is inert code on disk unless imported, and
nothing in this application imports it. If evidence is needed rather than
assertion, run under `strace -f -e trace=network` or an egress-blocking firewall
rule.

**Fonts must be bundled.** Nothing can be assumed installed on the target. Ship
the `.ttf` files in the repo and load them at startup with
`QFontDatabase.addApplicationFont`. Check redistribution is permitted — IBM Plex
Sans/Mono, JetBrains Mono and Inter are all OFL and safe. A condensed sans for
labels plus a monospace for numerics gets most of the way to the target look, and
monospace numerics stop readouts jittering as digits change.

**Licensing note (decision record).** PySide6 is LGPLv3 and is the official Qt
for Python binding. A Python import is dynamic linking, so it does not infect
application source — the obligation is only to let a recipient substitute a
different Qt build, which Python satisfies trivially. **Chosen over PyQt6, which
is GPLv3-or-commercial and would require releasing the whole work under GPLv3 if
this tool were ever distributed outside the organisation** (to a customer, a
partner, another contractor on the programme). Given that internal tools have a
habit of ending up inside deliveries, PySide6 removes the question rather than
deferring it.

---

## 9. Parked

Deliberately out of scope. Do not start these without a fresh decision.

- **Globe resolution upscale.** The horizon is a ~20-sided polygon at 1° spacing,
  but uniform refinement is the wrong axis: getting the silhouette sub-pixel needs
  ~0.033° global spacing = 58M points ≈ 700 MB of positions, and even 26M points
  still leaves visible faceting. The error is purely a limb phenomenon. The right
  fix is a **polar cap patch about the sub-point** — rings of constant central
  angle from nadir to horizon, spacing tightening toward the limb (a radial step
  is seen increasingly edge-on there, so its projected size collapses), outermost
  ring ~2000 points so the silhouette is smooth by construction, extended to
  ~1.05× the horizon angle to cover the coarse mesh's 243 m facet sag. ~800k
  points total, ~40 lines, regenerated on a sub-point threshold. Composes cleanly
  with DEM sampling and haze.
- **Terrain elevation (Copernicus GLO-30 via rasterio).** Only changes the picture
  over relief; also breaks invariant #2.
- **Local imagery tiles.** Current world texture is ~2 km/texel at the equator.
- **Sun modelling / dusk.** Explicitly not wanted.
- **Instanced rendering for airframes + single merged trail mesh.** Needed above a
  few hundred simultaneous aircraft; changes how actor transforms are structured,
  so decide the aircraft-count ceiling before Step 7 if that is in doubt.
