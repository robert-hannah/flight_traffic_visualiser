# data

Aircraft tracks and where they come from. **numpy and the stdlib only** — no VTK,
no Qt. There is a test that fails if that stops being true, because a worker
thread that could reach the scene is the one thing this design prevents.

| Module | Contains |
|---|---|
| `track.py` | `TrackPoint`, `TrackObservation`, `Track`, `TrackStore` |
| `sources.py` | `TrackSource` protocol, synthetic fleet, JSONL replay |
| `ingest.py` | `TrackReader` protocol, `DirectReader`, `ThreadedReader` |
| `pose.py` | ADS-B → heading, pitch and roll |

## Adding a source

Implement `poll(time_ms: int) -> list[TrackObservation]`. That is the whole
protocol. Register a **factory** for it in `build_source_catalogue()` in
`main.py`; the switch, the command layer and the ingest timer are all
source-agnostic.

**Stamp `time_ms` in milliseconds since the Unix epoch**, converting from
whatever your wire format carries. This is the source's job because it is the
only layer that knows what its own clock meant, and everything downstream — the
staleness sweep, the trails, a merged view — assumes every feed already agrees.

**It will be polled from startup whether or not it is the source on screen** —
that is what makes switching feeds instant. A source that costs something to run
unwatched (a metered API, a paid feed) needs that thinking about here.

**Your `poll` runs on a worker thread.** It may block on a socket. It must never
touch the scene, the camera, or anything VTK — rendering off the thread owning
the GL context is a hard crash, not an exception. Its only output is what it
returns.

## Who owns what

The worker **fetches**; the main thread **owns the store and the drawing**. The
handover is a bounded deque, not the `TrackStore` itself, and that is deliberate:

- `append` and `popleft` are each atomic, so neither side needs a lock. A dict
  written by the worker while the main thread iterates it to build meshes raises
  `RuntimeError: dictionary changed size during iteration` — intermittently.
- The store is not just "latest". Each `Track` carries a history deque for the
  trails, so ingest **accumulates and prunes** (`drop_stale`) rather than
  replaces. Replace semantics would lose intermediate points whenever a feed
  bursts, and the trails would come out gappy.

`main.py` drains on a `QTimer` at `--fps` (default 10 Hz), which is also the rate
traffic redraws at — aircraft only move on screen when a pump tick ingests.

## Time

**A timestamp is `_ms`, milliseconds since the Unix epoch. A duration is `_s`,
SI seconds.** The one place the project leaves SI, because epoch milliseconds are
what feeds carry on the wire — and having every source agree on one scale is what
lets reports be compared, sorted and expired without anything downstream
reconciling clocks.

`ReplayTrackSource` therefore **re-stamps** recorded reports onto the clock it is
polled on, rather than handing back the times in the file. A recording is old by
definition; its original timestamps would present every aircraft as hours stale
and the sweep would delete the lot on the first tick. Looping re-anchors, so the
reports keep advancing instead of jumping back a recording's length. The offset
is constant within a pass, so the gaps between reports survive — pitch and roll
are estimated from them.

## Attitude

**Nothing on the wire says which way an aircraft is pointing.** ADS-B carries
position, ground track, ground speed and vertical rate; yaw, pitch and roll are
reconstructed in `pose.py` from three of those fields and nothing else.

| Axis | From | Reports needed |
|---|---|---|
| Yaw | `ground_track_deg`, taken as-is | one |
| Pitch | `asin(vertical_rate_mps / ground_speed_mps)` | one |
| Roll | coordinated turn, `atan(turn_rate · speed / g)` | **two** — turn rate is a difference |

So an aircraft's first report always draws it wings-level. Both estimates are
clamped (±20° pitch, ±35° bank) because 1 Hz track angle is quantised and a
differenced turn rate spikes, and below 20 m/s the whole thing is skipped —
both relations divide by something meaningless.

Three deliberate approximations, each worth a few degrees:

- **Yaw is track, not heading.** In a crosswind the nose points off the path by
  the crab angle. ADS-B does not carry the nose direction.
- **Pitch is really flight path angle** — off ground speed rather than true
  airspeed (the difference is wind), and ignoring angle of attack. A cruising
  airliner draws exactly level where the real one sits a couple of degrees
  nose-up.
- **The turn is assumed coordinated**: no slip, no skid.

All three beat the alternative, which is every aircraft flat and pointing along
track.

## Merging feeds

A *feed* produces observations; a *view* is a pill. A combined view draws several
feeds from the **same readers**, so it shows the very same aircraft in the very
same places as the single-feed views, never a second copy free to drift. Because
the feeds already agree about what time it is, merging is a concatenation.

**The assumption: merged feeds do not share ICAO addresses.** Two aircraft
claiming one address collapse into a single track whose trail jumps between them.
A test asserts the shipped synthetic fleet and demo recording stay disjoint.

## Worth knowing

- **Everything is SI, except epoch timestamps.** ADS-B reports feet and knots on
  the wire; convert on the way in, not on the way out to the display. See *Time*
  above for the one exception and the naming rule that goes with it.
- **The ingest queue is bounded.** If the main thread stalls, old batches are
  dropped rather than replayed later as a burst. `dropped_batches` counts them.
- `DirectReader` exists so tests can drive ingest with their own clock and get
  the same answer every run.
