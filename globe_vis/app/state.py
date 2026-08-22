from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable, Mapping

import numpy as np

from globe_vis.cameras.state import CameraMode
from globe_vis.data.ingest import DirectReader, TrackReader
from globe_vis.data.pose import pose_from_track
from globe_vis.data.sources import TrackSource
from globe_vis.data.track import Track, TrackObservation, TrackStore
from globe_vis.geodesy.frames import GeodeticPlacement

if TYPE_CHECKING:
    # Type-checking only, so this module imports no VTK at runtime and can be
    # driven in a test with no display and no GL context.
    from globe_vis.cameras.controller import GlobeCameraController
    from globe_vis.scene.world import GlobalScene


class AppState:
    """Everything the UI can change, and the only place allowed to change it.

    WHY THIS EXISTS
        Panels call commands here instead of touching actors or the camera. That
        keeps "what happens on focus change" in one place rather than smeared
        across button callbacks, and lets the whole application be driven
        headless in a test - which is where the behaviour that can actually be
        wrong gets checked.

    Attributes are for reading. Write through the command methods, or listeners
    never hear about it.
    """

    def __init__(
        self,
        scene: GlobalScene,
        camera_controller: GlobeCameraController,
        track_store: TrackStore | None = None,
        render: Callable[[], None] | None = None,
        source_factories: Mapping[str, Callable[[], TrackSource]] | None = None,
        reader_factory: Callable[[TrackSource], TrackReader] | None = None,
    ):
        self._scene = scene
        self._camera_controller = camera_controller
        self._render = render if render is not None else (lambda: None)
        self._listeners: list[Callable[[AppState], None]] = []

        # Factories rather than instances: selecting a source starts it fresh,
        # so a replay rewinds and a synthetic fleet reseeds instead of resuming
        # wherever it was left. Insertion order is the order the UI offers them.
        self._source_factories: dict[str, Callable[[], TrackSource]] = dict(source_factories or {})
        # How a chosen source is read. Direct by default, which is deterministic
        # and needs no event loop; the application swaps in a threaded reader.
        self._reader_factory = reader_factory if reader_factory is not None else DirectReader
        self._reader: TrackReader | None = None
        self.active_source_name: str | None = None

        self.tracks = track_store if track_store is not None else TrackStore()
        self.camera_mode = CameraMode.GLOBAL
        self.focus_icao: str | None = None
        # Which aircraft the cursor is over. Separate from the focus: hovering
        # asks what something is, focusing says which one the tool is about.
        self.hovered_icao: str | None = None
        self.graticule_visible = True
        # Off by default: the minor lines only resolve once zoomed well in.
        self.minor_graticule_visible = False
        self.traffic_visible = True
        self.trails_visible = True

        if self._source_factories:
            self.set_source(next(iter(self._source_factories)))

    # -- notification ---------------------------------------------------------

    def add_listener(self, listener: Callable[[AppState], None]) -> None:
        """Register a callback fired after any command that changed something.

        Plain callables rather than Qt signals: this module must stay importable
        without Qt, and one notification per command is enough at this size.
        """
        self._listeners.append(listener)

    def _notify(self) -> None:
        for listener in self._listeners:
            listener(self)

    def _refresh_track_visuals(self) -> None:
        """Rebuild the track-driven meshes and put them back on screen.

        A rebuild leaves the per-point colours unset, so the camera pass has to
        run again afterwards - which also renders. That is why this goes through
        the controller rather than calling render directly.
        """
        self._scene.set_tracks(self.tracks, self.focus_icao)
        # The camera sits inside the focused aircraft in the pilot view, so that
        # one aircraft is not drawn at all - the mode is the only thing that
        # knows this, which is why it is decided here rather than in the scene.
        self._scene.set_hidden_aircraft(
            self.focus_icao if self.camera_mode is CameraMode.PILOT else None
        )
        # The attached views ride the focused aircraft, so its pose has to reach
        # the camera on every report, not only when the focus changes.
        self._camera_controller.set_focus_placement(self.focus_placement())
        self._camera_controller.apply_to_camera()

    def focus_placement(self) -> GeodeticPlacement | None:
        """Where the focused aircraft is and how it is oriented, or None.

        Attitude is estimated from the last two reports, since ADS-B carries none
        of it. One report is enough for a position but leaves the aircraft
        wings-level, which is what `pose_from_track` returns without a previous.
        """
        track = self.focus_track
        if track is None or track.latest is None:
            return None

        history = track.history
        previous = history[-2] if len(history) > 1 else None
        pose = pose_from_track(previous, history[-1])
        return GeodeticPlacement(
            latitude_rad=np.radians(history[-1].latitude_deg),
            longitude_rad=np.radians(history[-1].longitude_deg),
            height_m=history[-1].altitude_m,
            heading_rad=pose.heading_rad,
            pitch_rad=pose.pitch_rad,
            roll_rad=pose.roll_rad,
        )

    def _rebase_local_frame(self) -> None:
        """Move the local layer's origin under the newly focused aircraft.

        ON FOCUS CHANGE ONLY. Rebasing per frame or on a distance threshold would
        buy nothing - the camera follows an aircraft by moving itself, and the
        large aircraft-to-origin offset cancels before VTK downcasts to float32 -
        while costing a transform rebuild for every placed actor each time.
        """
        layers = getattr(self._camera_controller, "layers", None)
        track = self.focus_track
        if layers is None or track is None or track.latest is None:
            return
        layers.rebase(
            latitude_rad=np.radians(track.latest.latitude_deg),
            longitude_rad=np.radians(track.latest.longitude_deg),
            height_m=track.latest.altitude_m,
        )

    # -- camera ---------------------------------------------------------------

    def set_camera_mode(self, mode: CameraMode) -> None:
        """Switch view.

        The oblique and pilot views are attached to an aircraft, so asking for
        one without a focus raises rather than silently showing the global view
        under a label claiming otherwise.
        """
        if mode.needs_focus and self.focus_track is None:
            raise ValueError(f"{mode.value} view needs a focused aircraft")
        if mode is self.camera_mode:
            return
        self.camera_mode = mode
        self._camera_controller.set_mode(mode)
        # The attached views sit inside the atmosphere looking out, so the
        # backdrop is sky rather than space.
        self._scene.set_inside_atmosphere(mode.needs_focus)
        # Entering or leaving the cockpit also changes which aircraft are drawn.
        self._refresh_track_visuals()
        self._notify()

    def fly_to(self, latitude_deg: float, longitude_deg: float, altitude_km: float) -> None:
        """Move the global camera to a geodetic position."""
        self._camera_controller.fly_to(latitude_deg, longitude_deg, altitude_km)
        self._notify()

    # -- focus ----------------------------------------------------------------

    @property
    def focus_track(self) -> Track | None:
        """The focused aircraft, or None if nothing is focused."""
        return self.tracks.get(self.focus_icao) if self.focus_icao else None

    def set_focus(self, icao_address: str) -> None:
        """Focus an aircraft by ICAO address.

        Raises for an unknown address: focusing nothing at all is a worse outcome
        than a caller finding out its list was stale. Everything that follows a
        focus change - the NED rebase, the oblique camera's centre - hangs off
        this one method.
        """
        if icao_address not in self.tracks:
            raise KeyError(f"no track for {icao_address}")
        if icao_address == self.focus_icao:
            return
        self.focus_icao = icao_address
        self._rebase_local_frame()

        # Flown rather than jumped: a cut leaves the viewer working out where the
        # world went, and the move is what shows how far away the aircraft was.
        #
        # ORDER MATTERS. The flight is planned before the follow lock is set,
        # because following snaps the camera onto the aircraft on the next
        # report - and a flight planned from there has nowhere left to go.
        placement = self.focus_placement()
        if placement is not None:
            self._camera_controller.start_flight_to(placement)
        # Selecting an aircraft means wanting to watch it, so the global view
        # takes up the track until the user drags away from it.
        self._camera_controller.follow_focus = True

        self._refresh_track_visuals()
        self._notify()

    # -- hover ----------------------------------------------------------------

    @property
    def hovered_track(self) -> Track | None:
        """The aircraft under the cursor, or None if the cursor is over nothing."""
        return self.tracks.get(self.hovered_icao) if self.hovered_icao else None

    def hover_at_screen(self, x_px: float, y_px: float) -> str | None:
        """Note whichever aircraft the cursor is over, and report what that was.

        Notifies only when the answer changes. This runs on every mouse-move, and
        a listener that repaints the panels cannot run at that rate - but hovering
        on and off an aircraft happens at human speed.
        """
        return self._set_hovered(self._scene.pick_aircraft(x_px, y_px))

    def clear_hover(self) -> None:
        """Forget the hovered aircraft, for when the cursor leaves the view."""
        self._set_hovered(None)

    def _set_hovered(self, icao_address: str | None) -> str | None:
        if icao_address == self.hovered_icao:
            return icao_address
        self.hovered_icao = icao_address
        self._notify()
        return icao_address

    def focus_at_screen(self, x_px: float, y_px: float) -> str | None:
        """Focus whatever an on-screen click landed on, and report what that was.

        Clicking empty sky clears the focus rather than doing nothing: a click is
        how the focus was set, so it should be how it is unset too.
        """
        icao_address = self._scene.pick_aircraft(x_px, y_px)
        if icao_address is None:
            self.clear_focus()
            return None
        self.set_focus(icao_address)
        return icao_address

    def clear_focus(self) -> None:
        """Drop the focus, returning to an unfocused global picture.

        Takes the camera with it if it was riding the aircraft - a view attached
        to nothing is worse than the view it falls back to.
        """
        if self.focus_icao is None:
            return
        self.focus_icao = None
        self._camera_controller.follow_focus = False
        if self.camera_mode.needs_focus:
            self.camera_mode = CameraMode.GLOBAL
            self._camera_controller.set_mode(CameraMode.GLOBAL)
        self._refresh_track_visuals()
        self._notify()

    # -- layers ---------------------------------------------------------------

    def set_graticule_visible(self, visible: bool) -> None:
        """Show or hide the lat/lon graticule."""
        if visible == self.graticule_visible:
            return
        self.graticule_visible = visible
        self._scene.graticule.set_visible(visible)
        self._render()
        self._notify()

    def toggle_graticule(self) -> None:
        """Flip the graticule's visibility."""
        self.set_graticule_visible(not self.graticule_visible)

    def set_minor_graticule_visible(self, visible: bool) -> None:
        """Show or hide the one-degree subdivision of the graticule.

        Independent of the major graticule rather than nested under it: reading a
        position off the fine lines without the coarse ones to count from is not
        a state anyone wants, but the reverse is a normal way to work.
        """
        if visible == self.minor_graticule_visible:
            return
        self.minor_graticule_visible = visible
        if self._scene.minor_graticule is not None:
            self._scene.minor_graticule.set_visible(visible)
        self._render()
        self._notify()

    def toggle_minor_graticule(self) -> None:
        """Flip the minor graticule's visibility."""
        self.set_minor_graticule_visible(not self.minor_graticule_visible)

    def set_traffic_visible(self, visible: bool) -> None:
        """Show or hide aircraft, in whichever form they are being drawn.

        One toggle covers both the symbols and the airframes: which of the two is
        on screen is a distance decision, not something the user chose.
        """
        if visible == self.traffic_visible:
            return
        self.traffic_visible = visible
        self._scene.set_traffic_visible(visible)
        self._render()
        self._notify()

    def toggle_traffic(self) -> None:
        """Flip the traffic glyphs' visibility."""
        self.set_traffic_visible(not self.traffic_visible)

    def set_trails_visible(self, visible: bool) -> None:
        """Show or hide the track history trails."""
        if visible == self.trails_visible:
            return
        self.trails_visible = visible
        self._scene.trails.set_visible(visible)
        self._render()
        self._notify()

    def toggle_trails(self) -> None:
        """Flip the trails' visibility."""
        self.set_trails_visible(not self.trails_visible)

    # -- sources --------------------------------------------------------------

    @property
    def available_source_names(self) -> list[str]:
        """Selectable sources, in the order they should be offered."""
        return list(self._source_factories)

    def set_source(self, name: str) -> None:
        """Switch the feed, discarding everything the previous one produced.

        Tracks are cleared rather than merged: two feeds are two pictures of the
        world, and blending a replay's history into live traffic would produce
        aircraft that never existed. The focus goes with them, since the focused
        aircraft is unlikely to appear in the new feed.
        """
        if name not in self._source_factories:
            raise KeyError(f"no source named {name}")
        if name == self.active_source_name:
            return

        # Stop the old reader before starting the new one, or a worker thread
        # outlives the source it was reading and keeps queueing into nothing.
        self._stop_reader()
        self._reader = self._reader_factory(self._source_factories[name]())
        start = getattr(self._reader, "start", None)
        if start is not None:
            start()
        self.active_source_name = name
        self.tracks = TrackStore()
        self.focus_icao = None
        self._refresh_track_visuals()
        self._notify()

    def pump_source(self) -> list[TrackObservation]:
        """Take whatever the reader has ready and ingest it.

        MUST BE CALLED ON THE MAIN THREAD. Ingesting rebuilds meshes and renders,
        and rendering off the thread owning the GL context is a hard crash rather
        than an exception. Everything a worker thread does stops at the queue
        this drains.
        """
        if self._reader is None:
            return []
        observations = self._reader.drain()
        if observations:
            self.ingest_observations(observations)
            # Aircraft leave coverage without announcing it. Expiring them on the
            # same tick as the data arrives keeps the picture honest without a
            # second timer, and costs nothing when nothing has gone quiet.
            self.drop_stale_tracks(max(item.point.time_s for item in observations))
        return observations

    def _stop_reader(self) -> None:
        """Shut down the current reader, if any."""
        if self._reader is not None:
            self._reader.stop()
            self._reader = None

    def shutdown(self) -> None:
        """Stop reading. Call before the application exits, or a worker thread
        outlives the interpreter it was polling from."""
        self._stop_reader()

    # -- data -----------------------------------------------------------------

    def ingest_observations(self, observations: Iterable[TrackObservation]) -> None:
        """Take a batch of position reports into the track store.

        Called from the main thread only - the ingest step puts a queue in front
        of this, because rendering from a worker thread is a hard crash.
        """
        self.tracks.ingest_all(observations)
        self._refresh_track_visuals()
        self._notify()

    def drop_stale_tracks(self, now_s: float, timeout_s: float = 60.0) -> list[str]:
        """Remove tracks that have stopped reporting, returning their addresses.

        Clears the focus if the focused aircraft was one of them: an aircraft can
        leave coverage between a panel listing it and the user clicking it.
        """
        dropped = self.tracks.drop_stale(now_s, timeout_s)
        if not dropped:
            return dropped
        if self.focus_icao in dropped:
            # Same as a deliberate unfocus: the attached views lose their subject.
            self.clear_focus()
        if self.hovered_icao in dropped:
            # The cursor has not moved, but what it was over is gone.
            self.clear_hover()
        self._refresh_track_visuals()
        self._notify()
        return dropped
