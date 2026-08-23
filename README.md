# Globe Visualiser

Commercial-airliner monitoring over a textured WGS84 globe.

`plan.md` holds the architecture and the reasoning behind it. It is the original
design document, kept for the *why* — start with its status block, which says
what has since been built, dropped, or decided differently.

## Run

```bash
venv/bin/python main.py     # --fps HZ sets the redraw rate (default 10)
                            # hover an aircraft for a summary, click to focus and track it
                            # click sky to let go
                            # drag to look, wheel to zoom, Q/Esc quit
                            # 1 global · 2 oblique · 3 pilot  (2 and 3 need a focus)
                            # G graticule · M minor grid · T traffic · R trails
                            # GLOBE / DATA tabs above the view
venv/bin/pytest             # unit tests, no display needed
venv/bin/pytest -m gui      # shell tests, opens a real window (needs a GL context)
```

## Layout

```
globe_vis/
├── geodesy/    pure maths - WGS84, NED frames, horizon geometry. numpy only.
├── data/       tracks, sources, threaded ingest, ADS-B pose. numpy only.
├── scene/      VTK meshes and actors. no Qt.
├── cameras/    camera state and interactor ownership.
├── app/        AppState - every command the UI can issue. No VTK, no Qt.
└── ui/         Qt shell - tabs, docks, bars, theme. No VTK beyond QtInteractor.
```

`main.py` is the composition root: it is the only module that knows about both
the scene and the camera, and it hands the window a builder rather than letting
the UI reach into either.

## Adding a data source

Three steps, and nothing outside them changes — the source pill switch, the
command layer and the ingest timer are all source-agnostic:

1. Write a class with `poll(time_ms: int) -> list[TrackObservation]`. That is
   the whole `TrackSource` protocol (`data/sources.py`). Stamp `time_ms` in
   **milliseconds since the Unix epoch**, converting from whatever your wire
   format carries — every feed agreeing on one scale is what lets reports be
   compared and expired together. It runs on a **worker thread**, so it may block
   on a socket — but it must never touch the scene, the camera or anything VTK.
   Rendering off the thread owning the GL context is a hard crash, not an
   exception. Its only output is the observations it returns.
2. Add a **factory** for it to `build_source_catalogue()` in `main.py`. Factories,
   not instances, so the command layer owns the feed's lifetime. Insertion order
   is the order the pills appear in. **Every registered source runs from startup**
   on its own thread, into its own store — switching pills is instant and the
   feed left behind keeps collecting, so its trails stay honest about time.
3. If its backing data can be missing, guard the entry — a source that cannot run
   should not be offered.

The **MERGED** pill draws every registered feed at once, from the same readers,
so it shows the same aircraft in the same places as the individual pills — a
plain concatenation, because the feeds already agree on the clock. It assumes
they do not share ICAO addresses; a test asserts the shipped two stay disjoint.

`recordings/demo_traffic.jsonl` is a recorded synthetic session backing the
REPLAY source, so there is always a working second feed on an airgapped machine.
Write your own with `data.sources.write_jsonl`.

Dependencies run one way: `geodesy` and `data` import nothing but numpy, `scene`
and `cameras` may import them, and `ui` reaches the scene only through `app`.

## Views

| View | Camera | Drag | Wheel |
|---|---|---|---|
| Global | Orbits the earth's centre, tracking the focus | Ground follows the cursor (releases the track) | Altitude |
| Oblique | Orbits the focused aircraft | Azimuth and elevation | Orbit range |
| Pilot | Sits in the focused aircraft | Turns the pilot's head | Field of view |

All three are one `CameraPose` in ECEF scene units, split across the two render
layers by `cameras/derive.py`. The global view is the orbit camera about the
earth's centre — azimuth is longitude, elevation is latitude — not a separate
implementation. Each view keeps its own pose, so switching away and back returns
to where you left it.

## Aircraft

Two representations, swapped by apparent size:

- **Symbol** — a plan-view silhouette on the globe layer, a constant 22 px at any
  zoom, rotated to ground track.
- **Airframe** — real geometry on the local layer, in body-frame metres, drawn
  once it would be bigger than the symbol (about 2.9 km away for a narrowbody)
  and only within 50 km of the frame origin.

Every airframe shares one mesh and one mapper; only the actor transform differs.
That makes it structurally impossible for a world position to reach a vertex
array — the invariant the whole two-frame design exists to protect, and there is
a test that walks the local layer's actors and asserts it.

**Which way an aircraft points is estimated, not reported.** ADS-B carries no
attitude, so `data/pose.py` reconstructs yaw from ground track, pitch from
vertical rate over ground speed, and roll from the change in track between two
reports via the coordinated-turn relation. Each is a few degrees off — the nose
is not the track in a crosswind, and a cruising airliner draws level where the
real one sits slightly nose-up. `globe_vis/data/README.md` → *Attitude* has the
full list and why each is accepted.

## Frames

Two, and mixing them up is the easiest way to break this code.

- **Scene units** — layer 0, about the earth's centre. `1.0` is the WGS84
  semi-major axis. The globe, graticule, traffic symbols and trails live here.
- **Local NED metres** — layer 1, about an origin under the focused aircraft.
  North, East, **Down**: altitude is *negative* z. Airframes live here.

NED rather than ENU because aircraft attitude is defined in it — heading about
down, pitch about east, roll about the nose — so a level northbound aircraft is
the identity rotation. The local frame is rebased **on focus change only**, and a
rebase rotates as well as translates, so placements are stored geodetically
(`GeodeticPlacement`) and their transforms regenerated.

## Known limits

Things that look like bugs and are not:

- **The imagery is ~2 km/texel.** Below a few hundred km the ground goes blocky.
  Higher-resolution local tiles are a parked decision in `plan.md` §9.
- **The globe's silhouette is a ~20-sided polygon at the limb.** Uniform
  refinement is the wrong fix; §9 explains what the right one would be.
- **Aircraft are a generic narrowbody** whatever the type says. Real models were
  dropped; the type→size-class registry is where they would slot in.
- **Fonts are not bundled**, so an airgapped target falls back to whatever it
  has. One constant in `ui/theme.py` and a `QFontDatabase` call once licensed
  files are in the repo.
- **Aircraft carry no standing labels.** Hovering one names it; finding a
  particular callsign among many still means the list, not the map.

World map sourced from:
https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/base-topography-bathymetry/
