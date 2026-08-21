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

Implement `poll(time_s: float) -> list[TrackObservation]`. That is the whole
protocol. Register a **factory** for it in `build_source_catalogue()` in
`main.py`; the switch, the command layer and the ingest timer are all
source-agnostic.

**Your `poll` runs on a worker thread.** It may block on a socket. It must never
touch the scene, the camera, or anything VTK — rendering off the thread owning
the GL context is a hard crash, not an exception. Its only output is what it
returns.

## Worth knowing

- **Everything is SI.** ADS-B reports feet and knots on the wire; convert on the
  way in, not on the way out to the display.
- **Attitude is estimated, not reported.** `pose_from_track` derives pitch from
  vertical rate and roll from the coordinated-turn relation. Both are clamped,
  because 1 Hz track angle is quantised and a differenced turn rate spikes.
- **The ingest queue is bounded.** If the main thread stalls, old batches are
  dropped rather than replayed later as a burst. `dropped_batches` counts them.
- `DirectReader` exists so tests can drive ingest with their own clock and get
  the same answer every run.
