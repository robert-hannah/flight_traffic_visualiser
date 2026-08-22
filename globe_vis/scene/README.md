# scene

Everything drawn. VTK and PyVista live here; **Qt does not**.

| Module | Contains |
|---|---|
| `world.py` | `GlobalScene` — one handle on every drawable, and `add_global_scene` |
| `layers.py` | `RenderLayers` — the two render layers and the local frame |
| `globe.py` | The textured WGS84 ellipsoid |
| `graticule.py` | Lat/lon lines with the limb fade, major and minor |
| `traffic.py` | Plan-view aircraft symbols, and click picking |
| `trails.py` | Position history as one mesh of many polylines |
| `aircraft.py` | Airframe geometry and its actors on the local layer |

## Two layers, two frames

| Layer | Units | Holds |
|---|---|---|
| 0 | Scene units (1.0 = equatorial radius) | Globe, graticule, symbols, trails |
| 1 | Local NED metres | Airframes |

**Layer 1 is drawn unconditionally over layer 0.** Each layer clears depth but
not colour, so nothing on layer 1 can be hidden by the globe. That is valid only
because everything on layer 1 is airborne and within 50 km. It breaks the day
terrain elevation is added and a mountain can occlude an aircraft.

## Rules

- **Never bake a world position into a vertex array.** Airframes are built in
  body-frame metres about their own origin and placed by the actor transform,
  where VTK composes in double precision. At globe scale a float32 vertex
  quantises to 0.76 m — 49 steps across an A320. A test walks the local layer
  and enforces this.
- **One mesh, many actors.** Every airframe shares a single `PolyData` and
  mapper. That is what makes the rule above structural rather than a convention.
- **One mesh, many polylines** for anything line-shaped. A hundred actors is a
  hundred draw calls; per-point RGBA rewritten each frame does the fading.
- **The minor graticule is a second mesh, not a denser first one.** It omits the
  lines the major one already draws, so either toggles without touching the other
  and no line is drawn twice. Both skip their alpha pass while hidden — at one
  degree that is ~182k points not rewritten per mouse-move.
- **Rebuild wholesale on data, recolour on camera.** Data arrives at ~1 Hz;
  camera passes run on every mouse-move. Keep the two separate.
- PyVista **rejects zero-length point arrays**, so "nothing to draw" is a single
  transparent placeholder point, not an empty mesh.
