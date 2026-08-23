from __future__ import annotations

import threading
import time

import pytest

from globe_vis.data.ingest import DirectReader, ThreadedReader, TrackReader
from globe_vis.data.track import TrackObservation, TrackPoint

# Long enough that a loaded machine still gets there, short enough that a genuine
# hang fails the run rather than stalling it.
DEADLINE_S = 5.0


def observation(icao_address: str, time_ms: float = 0.0) -> TrackObservation:
    return TrackObservation(
        icao_address=icao_address,
        point=TrackPoint(time_ms=time_ms, latitude_deg=51.5, longitude_deg=-0.12, altitude_m=10_000.0),
    )


class CountingSource:
    """Reports one aircraft per poll and records which thread asked."""

    def __init__(self):
        self.polls = 0
        self.polling_threads: set[str] = set()

    def poll(self, time_ms: float) -> list[TrackObservation]:
        self.polls += 1
        self.polling_threads.add(threading.current_thread().name)
        return [observation("ABC123", time_ms)]


class SilentSource:
    """Never has anything to report."""

    def poll(self, time_ms: float) -> list[TrackObservation]:
        return []


class BrokenSource:
    """Fails the way a network feed fails."""

    def __init__(self):
        self.polls = 0

    def poll(self, time_ms: float) -> list[TrackObservation]:
        self.polls += 1
        raise ConnectionResetError("feed dropped")


def wait_until(predicate, deadline_s: float = DEADLINE_S) -> bool:
    """Poll a condition until it holds or the deadline passes."""
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# -- the direct reader --------------------------------------------------------

def test_the_direct_reader_polls_on_the_calling_thread():
    """Deterministic by construction, which is why the tests use it."""
    source = CountingSource()
    reader = DirectReader(source, clock=lambda: 1)
    assert len(reader.drain()) == 1
    assert source.polls == 1
    assert source.polling_threads == {threading.current_thread().name}


def test_the_direct_reader_uses_the_clock_it_was_given():
    times_ms = iter([10, 11])
    reader = DirectReader(CountingSource(), clock=lambda: next(times_ms))
    assert reader.drain()[0].point.time_ms == 10
    assert reader.drain()[0].point.time_ms == 11


def test_both_readers_satisfy_the_protocol():
    assert isinstance(DirectReader(SilentSource()), TrackReader)
    assert isinstance(ThreadedReader(SilentSource()), TrackReader)


# -- the threaded reader ------------------------------------------------------

def test_the_worker_polls_off_the_main_thread():
    """The whole point: a blocking feed must not stall the thread that renders."""
    source = CountingSource()
    reader = ThreadedReader(source, interval_s=0.01)
    reader.start()
    try:
        assert wait_until(lambda: source.polls > 0)
        assert threading.current_thread().name not in source.polling_threads
    finally:
        reader.stop()


def test_draining_returns_what_the_worker_collected():
    reader = ThreadedReader(CountingSource(), interval_s=0.01)
    reader.start()
    try:
        # Waits without draining, or the wait would consume what it is waiting for.
        assert wait_until(lambda: len(reader._queue) > 0)
        observations = reader.drain()
        assert observations
        assert all(item.icao_address == "ABC123" for item in observations)
    finally:
        reader.stop()


def test_draining_an_empty_queue_is_quiet_rather_than_blocking():
    reader = ThreadedReader(SilentSource(), interval_s=0.01)
    reader.start()
    try:
        assert reader.drain() == []
    finally:
        reader.stop()


def test_batches_arrive_oldest_first():
    reader = ThreadedReader(CountingSource(), interval_s=0.01)
    reader.start()
    try:
        assert wait_until(lambda: len(reader._queue) >= 3)
        reader.stop()
        times = [item.point.time_ms for item in reader.drain()]
        assert times == sorted(times)
    finally:
        reader.stop()


def test_a_stalled_main_thread_drops_the_stale_batches():
    """Bounded queue: for live traffic, losing old positions beats growing without
    bound and then replaying a burst of history."""
    reader = ThreadedReader(CountingSource(), interval_s=0.001, queue_depth=5)
    reader.start()
    try:
        assert wait_until(lambda: reader.dropped_batches > 0)
        assert len(reader._queue) <= 5
    finally:
        reader.stop()


def test_a_failing_source_stops_the_worker_instead_of_spinning():
    source = BrokenSource()
    reader = ThreadedReader(source, interval_s=0.01)
    reader.start()
    try:
        assert wait_until(lambda: not reader.is_running)
        assert isinstance(reader.last_error, ConnectionResetError)
        # Stopped, rather than looping on a source that fails every time.
        assert source.polls == 1
        assert reader.drain() == []
    finally:
        reader.stop()


def test_stopping_joins_the_worker():
    reader = ThreadedReader(CountingSource(), interval_s=0.01)
    reader.start()
    assert wait_until(lambda: reader.is_running)
    reader.stop()
    assert not reader.is_running


def test_stopping_twice_is_harmless():
    reader = ThreadedReader(CountingSource(), interval_s=0.01)
    reader.start()
    reader.stop()
    reader.stop()
    assert not reader.is_running


def test_starting_twice_does_not_make_a_second_worker():
    reader = ThreadedReader(CountingSource(), interval_s=0.01)
    reader.start()
    first = reader._thread
    reader.start()
    try:
        assert reader._thread is first
    finally:
        reader.stop()


def test_a_stopped_reader_keeps_what_it_already_collected():
    """Stopping is not discarding: whatever arrived before the stop is still
    there to be drained."""
    reader = ThreadedReader(CountingSource(), interval_s=0.01)
    reader.start()
    assert wait_until(lambda: len(reader._queue) > 0)
    reader.stop()
    assert reader.drain()


def test_the_ingest_layer_pulls_in_no_vtk_or_qt():
    """A worker thread that could reach the scene is the one thing this design
    exists to prevent, so it must not even be able to import it."""
    import subprocess
    import sys
    from pathlib import Path

    probe = (
        "import sys; import globe_vis.data.ingest; "
        "print([n for n in sys.modules "
        "if n.split('.')[0] in ('vtk', 'vtkmodules', 'pyvista', 'PySide6')])"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True, text=True, check=True,
    )
    assert completed.stdout.strip() == "[]"
