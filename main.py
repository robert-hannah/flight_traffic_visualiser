from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

# PySide6 must be imported before PyVista or VTK: VTK binds to whichever Qt
# binding is already imported, and two Qt libraries in one process crash in ways
# that look like nothing.
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

import numpy as np
import pyvista as pv

from globe_vis.app.state import AppState
from globe_vis.cameras.controller import GlobeCameraController
from globe_vis.cameras.derive import CameraPose
from globe_vis.cameras.state import CameraMode
from globe_vis.data.ingest import ThreadedReader
from globe_vis.data.sources import ReplayTrackSource, SyntheticTrackSource, TrackSource
from globe_vis.geodesy.frames import NedFrame
from globe_vis.geodesy.raycast import view_ray_geodetic
from globe_vis.scene.layers import RenderLayers
from globe_vis.scene.world import GlobalScene, add_global_scene
from globe_vis.ui.main_window import MainWindow
from globe_vis.ui.theme import apply_base_style

WORLD_TEXTURE_PATH = Path(__file__).parent / "world_map.jpg"
DEMO_RECORDING_PATH = Path(__file__).parent / "recordings" / "demo_traffic.jsonl"

# How often the main thread drains the ingest queue. Faster than the ~1 Hz data
# rate on purpose, so frame rate is not tied to report rate.
SOURCE_PUMP_INTERVAL_MS = 100

# Camera flights are animated, so they need a frame rate rather than a data rate.
CAMERA_TICK_INTERVAL_MS = 16

START_LATITUDE_DEG = 51.5
START_LONGITUDE_DEG = -0.12
START_ALTITUDE_KM = 12_000.0


def format_geodetic(latitude_rad: float, longitude_rad: float) -> str:
    """Format a position as hemisphere-suffixed degrees, e.g. '51.5000 N  0.1200 W'.

    Four decimal places is about 11 m, finer than the imagery and coarse enough
    that the last digit is not permanently flickering during a drag.
    """
    latitude_deg, longitude_deg = np.degrees(latitude_rad), np.degrees(longitude_rad)
    return (
        f"{abs(latitude_deg):8.4f}° {'N' if latitude_deg >= 0.0 else 'S'}   "
        f"{abs(longitude_deg):9.4f}° {'E' if longitude_deg >= 0.0 else 'W'}"
    )


def make_pose_readout(window: MainWindow, controller: GlobeCameraController):
    """Build the callback that keeps the bottom bar in step with the camera.

    Lives here rather than in the UI or the camera because it is the one place
    allowed to know about both.

    ONLY IN THE GLOBAL VIEW
        The readout answers "what is under the middle of the screen", which is a
        useful question when looking down at the earth and a misleading one from
        an aircraft: the oblique view's centre is the aircraft, not the ground
        behind it, and the pilot's is usually sky. The focused aircraft's own
        position is in the telemetry panel, where it is not pretending to be
        anything else.

    NOT AN AppState COMMAND
        Camera pose changes fire on every mouse-move during a drag. Routing them
        through the command layer's notify would repaint every listener dozens of
        times a second, so continuous pose stays on the controller's own hook and
        AppState carries the discrete changes.
    """
    def update(pose: CameraPose) -> None:
        if controller.mode is not CameraMode.GLOBAL:
            window.bottom_bar.set_centre("")
            return

        view_direction = pose.focal_point_radii - pose.position_radii
        view_direction /= np.linalg.norm(view_direction)
        # Geodetic, which differs from the camera's own geocentric latitude by
        # up to 21 km on the ground.
        ground = view_ray_geodetic(pose.position_radii, view_direction)
        window.bottom_bar.set_centre(format_geodetic(*ground) if ground else "")

    return update


def build_source_catalogue() -> dict[str, Callable[[], TrackSource]]:
    """The feeds the source switch offers, in the order it offers them.

    Factories, not instances, so selecting a source starts it fresh. Adding a
    live ADS-B feed later is one more entry here and nothing else - the switch,
    the command layer and the ingest timer are all source-agnostic. Sources whose
    backing data is missing are left out rather than offered and broken.
    """
    catalogue: dict[str, Callable[[], TrackSource]] = {
        "SYNTHETIC": lambda: SyntheticTrackSource.random_fleet(
            aircraft_count=40, seed=0,
            centre_latitude_deg=START_LATITUDE_DEG, centre_longitude_deg=START_LONGITUDE_DEG,
        ),
    }
    if DEMO_RECORDING_PATH.exists():
        catalogue["REPLAY"] = lambda: ReplayTrackSource(DEMO_RECORDING_PATH, loop=True)
    return catalogue


def build_scene(plotter: pv.Plotter) -> tuple[GlobalScene, GlobeCameraController]:
    """Populate the render view and take control of its cameras.

    Returned objects are held by the window purely to keep them alive.
    """
    # Layer 1's origin starts under the opening view. It is rebased on focus
    # change once there is something to focus on.
    layers = RenderLayers(plotter, ned_frame=NedFrame(
        np.radians(START_LATITUDE_DEG), np.radians(START_LONGITUDE_DEG), 0.0
    ))
    scene = add_global_scene(plotter, WORLD_TEXTURE_PATH, layers=layers)
    controller = GlobeCameraController(plotter, scene=scene, layers=layers)
    controller.fly_to(START_LATITUDE_DEG, START_LONGITUDE_DEG, START_ALTITUDE_KM)
    return scene, controller


def main() -> int:
    """Start the Qt application. Qt owns the event loop; VTK no longer runs one."""
    application = QApplication(sys.argv)
    # Before any widget exists, or half the application keeps the native style.
    apply_base_style(application)

    window = MainWindow(scene_builder=build_scene)
    scene, controller = window.scene

    # Qt keeps the fractional wheel delta that VTK's own handler discards.
    window.wheel_zoom_handler = controller.zoom_by_notches
    controller.on_pose_changed = make_pose_readout(window, controller)
    controller.apply_to_camera()  # populates the readouts before the first frame

    app_state = AppState(
        scene=scene,
        camera_controller=controller,
        render=window.interactor.render,
        source_factories=build_source_catalogue(),
        # Each source gets its own worker thread; the timer below is the only
        # thing that touches the scene.
        reader_factory=ThreadedReader,
    )
    window.bind_app_state(app_state)
    # Clicking an aircraft focuses it; clicking empty sky lets it go.
    controller.on_click = app_state.focus_at_screen

    # Draining on the main thread is not a detail: rendering may only happen on
    # the thread owning the GL context. Ticking faster than the ~1 Hz data rate
    # also decouples frame rate from report rate.
    pump_timer = QTimer(window)
    pump_timer.timeout.connect(app_state.pump_source)
    pump_timer.start(SOURCE_PUMP_INTERVAL_MS)
    # Advances a flight to a newly selected aircraft. A no-op the rest of the
    # time, which is most of it.
    camera_timer = QTimer(window)
    camera_timer.timeout.connect(controller.advance_flight)
    camera_timer.start(CAMERA_TICK_INTERVAL_MS)

    # Stop the worker before the interpreter goes away underneath it.
    application.aboutToQuit.connect(app_state.shutdown)

    window.show()
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
