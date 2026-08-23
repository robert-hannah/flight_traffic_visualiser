from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Protocol, runtime_checkable

from globe_vis.data.sources import TrackSource
from globe_vis.data.track import TrackObservation


def epoch_ms() -> int:
    """Milliseconds since the Unix epoch - the scale every timestamp is stamped on.

    `time.time_ns` rather than `time.time` so the millisecond is exact rather
    than rounded out of a float that is already carrying a 1.7-trillion offset.
    """
    return time.time_ns() // 1_000_000

# How often the worker asks its source for data. Faster than the ~1 Hz report
# rate so a batch waits at most this long, slow enough that a quiet source costs
# nothing. A blocking network source ignores this entirely - it simply returns
# when its socket does, which is the reason it is on a thread at all.
DEFAULT_POLL_INTERVAL_S = 0.05

# Batches held before the oldest is dropped. If the main thread stalls for ten
# seconds, the right answer for live traffic is to lose the stale positions
# rather than to grow without bound and then show a burst of history.
DEFAULT_QUEUE_DEPTH = 200


@runtime_checkable
class TrackReader(Protocol):
    """Something the main thread can take observations from without blocking."""

    def drain(self) -> list[TrackObservation]:
        """Return everything available now, oldest first. Never blocks."""
        ...

    def stop(self) -> None:
        """Release whatever the reader owns. Safe to call more than once."""
        ...


@dataclass
class DirectReader:
    """Polls its source on the calling thread.

    The deterministic option: no threads, no timing, so a test drives it with its
    own clock and gets the same answer every run. Also what a headless replay
    would use, where there is no event loop to keep responsive.
    """

    source: TrackSource
    clock: Callable[[], int] = epoch_ms

    def drain(self) -> list[TrackObservation]:
        """Poll the source once and hand back whatever it produced."""
        return list(self.source.poll(self.clock()))

    def stop(self) -> None:
        """Nothing to release."""


@dataclass
class ThreadedReader:
    """Polls its source on a background thread into a queue the main thread drains.

    WHY A THREAD AT ALL
        A live feed blocks on a socket. Doing that on the Qt main thread freezes
        the window between reports, and the whole picture is only as smooth as
        the slowest read.

    WHAT THE WORKER MUST NEVER DO
        Touch the scene, the camera, or anything VTK. Rendering may only happen
        on the thread owning the GL context, and calling into it from here is a
        hard crash rather than an exception you could catch. The worker's entire
        contract is: poll the source, append to the queue, repeat.

    A deque with a maxlen is the whole synchronisation: append and popleft are
    each atomic, so neither side can see a half-written batch and neither needs
    a lock.
    """

    source: TrackSource
    interval_s: float = DEFAULT_POLL_INTERVAL_S
    #: Wall clock, not monotonic: what it returns is stamped onto observations and
    #: leaves the process, so it has to be a time the outside world agrees on. The
    #: poll interval below is a duration and needs no clock at all.
    clock: Callable[[], int] = epoch_ms
    queue_depth: int = DEFAULT_QUEUE_DEPTH

    _queue: deque[list[TrackObservation]] = field(init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _stopping: threading.Event = field(init=False, repr=False)
    #: Whatever the source last raised, for a caller that wants to report it.
    last_error: BaseException | None = field(default=None, init=False)
    #: Batches dropped because the main thread could not keep up.
    dropped_batches: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._queue = deque(maxlen=self.queue_depth)
        self._stopping = threading.Event()

    def start(self) -> None:
        """Begin polling. Does nothing if already running."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name=f"ingest-{type(self.source).__name__}", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        """The worker loop. Only ever reads the source and appends to the queue."""
        while not self._stopping.is_set():
            try:
                observations = self.source.poll(self.clock())
            except Exception as error:  # noqa: BLE001 - a feed may fail any way it likes
                # Stop rather than spin: a source that raises once usually raises
                # every time, and a hot loop of failures helps nobody.
                self.last_error = error
                return
            if observations:
                if len(self._queue) == self._queue.maxlen:
                    self.dropped_batches += 1
                self._queue.append(list(observations))
            self._stopping.wait(self.interval_s)

    def drain(self) -> list[TrackObservation]:
        """Take every queued batch, oldest first. Called on the main thread."""
        observations: list[TrackObservation] = []
        while True:
            try:
                observations.extend(self._queue.popleft())
            except IndexError:
                return observations

    @property
    def is_running(self) -> bool:
        """Whether the worker thread is still alive."""
        return self._thread is not None and self._thread.is_alive()

    def stop(self, timeout_s: float = 2.0) -> None:
        """Ask the worker to finish and wait for it. Safe to call more than once."""
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
            self._thread = None
