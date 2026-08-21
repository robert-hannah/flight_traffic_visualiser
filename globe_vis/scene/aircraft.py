from __future__ import annotations

from typing import Iterable

import numpy as np
import pyvista as pv
import vtk
from numpy.typing import NDArray

from globe_vis.cameras.derive import ViewGeometry
from globe_vis.data.pose import pose_from_track
from globe_vis.data.track import Track
from globe_vis.geodesy.frames import GeodeticPlacement
from globe_vis.geodesy.wgs84 import geodetic_to_ecef_m, metres_to_radii
from globe_vis.scene.layers import RenderLayers
from globe_vis.scene.traffic import SYMBOL_LENGTH_PX

# Narrowbody twin, standing in for every type until the type registry lands.
DEFAULT_LENGTH_M = 37.6
DEFAULT_SPAN_M = 35.8

# Beyond this an airframe is a handful of pixels and the local layer is the wrong
# place for it anyway - and, more importantly, layer 1 is drawn unconditionally
# over layer 0, so anything further than line of sight would show through the
# earth. 50 km is comfortably inside the horizon at cruise.
AIRFRAME_RANGE_M = 50_000.0

AIRFRAME_COLOUR = (0.82, 0.84, 0.87)
FOCUS_AIRFRAME_COLOUR = (1.0, 1.0, 1.0)

# Body-frame proportions, as fractions of overall length. Eyeballed against a
# narrowbody planform - close enough to read as an airliner, and every one of
# them is replaced wholesale when real models arrive.
FUSELAGE_RADIUS = 0.048
FUSELAGE_LENGTH = 0.66
NOSE_LENGTH = 0.17
TAIL_LENGTH = 0.17
WING_ROOT_X = 0.06
WING_ROOT_CHORD = 0.20
WING_TIP_X = -0.10
WING_TIP_CHORD = 0.07
TAILPLANE_X = -0.40
TAILPLANE_CHORD = 0.10
TAILPLANE_SPAN_FRACTION = 0.36
FIN_ROOT_X = -0.30
FIN_TIP_X = -0.44
FIN_HEIGHT = 0.14
FIN_TIP_CHORD = 0.07


def _flat_polygon(points_m: NDArray[np.float64]) -> pv.PolyData:
    """A single flat face from its corner points, shape (N, 3)."""
    face = np.concatenate([[len(points_m)], np.arange(len(points_m))])
    return pv.PolyData(points_m, faces=face)


def build_airframe(length_m: float = DEFAULT_LENGTH_M, span_m: float = DEFAULT_SPAN_M) -> pv.PolyData:
    """An airliner in BODY-FRAME METRES: x forward, y right, z down.

    About its own origin, never about a position on the earth. That is the whole
    point: at globe scale a float32 vertex quantises to 0.76 m, which is 49 steps
    across an A320, so placement has to live in the actor's transform where it is
    composed in double precision.

    Deliberately crude - lifting surfaces are flat plates - because it is
    scaffolding for the glTF models, and shape reads at range long before detail
    does.
    """
    half_span_m = span_m * 0.5
    fuselage = pv.Cylinder(
        center=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0),
        radius=FUSELAGE_RADIUS * length_m, height=FUSELAGE_LENGTH * length_m, resolution=16,
    )
    nose = pv.Cone(
        center=((FUSELAGE_LENGTH * 0.5 + NOSE_LENGTH * 0.5) * length_m, 0.0, 0.0),
        direction=(1.0, 0.0, 0.0),
        radius=FUSELAGE_RADIUS * length_m, height=NOSE_LENGTH * length_m, resolution=16,
    )
    tail_cone = pv.Cone(
        center=(-(FUSELAGE_LENGTH * 0.5 + TAIL_LENGTH * 0.5) * length_m, 0.0, 0.0),
        direction=(-1.0, 0.0, 0.0),
        radius=FUSELAGE_RADIUS * length_m, height=TAIL_LENGTH * length_m, resolution=16,
    )

    parts = [fuselage, nose, tail_cone]
    for side in (1.0, -1.0):
        parts.append(_flat_polygon(np.array([
            [WING_ROOT_X * length_m, 0.0, 0.0],
            [WING_TIP_X * length_m, side * half_span_m, 0.0],
            [(WING_TIP_X - WING_TIP_CHORD) * length_m, side * half_span_m, 0.0],
            [(WING_ROOT_X - WING_ROOT_CHORD) * length_m, 0.0, 0.0],
        ])))
        parts.append(_flat_polygon(np.array([
            [TAILPLANE_X * length_m, 0.0, 0.0],
            [(TAILPLANE_X - TAILPLANE_CHORD * 0.4) * length_m,
             side * half_span_m * TAILPLANE_SPAN_FRACTION, 0.0],
            [(TAILPLANE_X - TAILPLANE_CHORD) * length_m,
             side * half_span_m * TAILPLANE_SPAN_FRACTION, 0.0],
            [(TAILPLANE_X - TAILPLANE_CHORD) * length_m, 0.0, 0.0],
        ])))

    # The fin stands in the x-z plane, and up is NEGATIVE z in body axes.
    parts.append(_flat_polygon(np.array([
        [FIN_ROOT_X * length_m, 0.0, 0.0],
        [FIN_TIP_X * length_m, 0.0, -FIN_HEIGHT * length_m],
        [(FIN_TIP_X - FIN_TIP_CHORD) * length_m, 0.0, -FIN_HEIGHT * length_m],
        [(FIN_ROOT_X - TAILPLANE_CHORD) * length_m, 0.0, 0.0],
    ])))

    airframe = parts[0]
    for part in parts[1:]:
        airframe = airframe.merge(part)
    return airframe


def placement_from_track(track: Track) -> GeodeticPlacement | None:
    """Where a track's aircraft is and how it is oriented, or None if unseen.

    Attitude comes from the last two reports, since ADS-B carries none of it.
    """
    if track.latest is None:
        return None
    history = track.history
    pose = pose_from_track(history[-2] if len(history) > 1 else None, history[-1])
    return GeodeticPlacement(
        latitude_rad=np.radians(history[-1].latitude_deg),
        longitude_rad=np.radians(history[-1].longitude_deg),
        height_m=history[-1].altitude_m,
        heading_rad=pose.heading_rad,
        pitch_rad=pose.pitch_rad,
        roll_rad=pose.roll_rad,
    )


class AircraftActors:
    """Airframes on the local layer, one actor per aircraft near the frame origin.

    ONE MESH, MANY ACTORS
        Every aircraft shares a single PolyData and mapper; only the transform
        differs. Sharing makes it structurally impossible for a world position to
        end up in a vertex array, which is the invariant this whole layer exists
        to protect - and it is also what makes a fleet cheap.

    WHY ONLY THE NEARBY ONES
        Layer 1 clears the depth buffer, so an airframe on the far side of the
        planet would be drawn straight through it. Everything beyond the range
        cut stays a symbol on the globe layer, where the earth can occlude it.
    """

    def __init__(
        self,
        layers: RenderLayers,
        length_m: float = DEFAULT_LENGTH_M,
        span_m: float = DEFAULT_SPAN_M,
        range_m: float = AIRFRAME_RANGE_M,
    ):
        self.layers = layers
        self.range_m = range_m
        self.length_m = length_m
        self.visible = True

        self.mesh = build_airframe(length_m, span_m)
        self._mapper = vtk.vtkPolyDataMapper()
        self._mapper.SetInputData(self.mesh)

        self._actors: dict[str, vtk.vtkActor] = {}
        self._placements: dict[str, GeodeticPlacement] = {}
        # An aircraft the camera is inside. Nobody sees their own airframe from
        # the flight deck, and drawing it puts the nose cone across the view.
        self.hidden_icao_address: str | None = None
        # Which aircraft are currently drawn as geometry rather than as a symbol.
        self.drawn_icao_addresses: frozenset[str] = frozenset()

    def set_tracks(self, tracks: Iterable[Track], focus_icao: str | None = None) -> None:
        """Place an airframe for every track within range of the frame origin."""
        origin_ecef_m = self.layers.ned_frame.origin_ecef_m
        wanted: dict[str, GeodeticPlacement] = {}

        for track in tracks:
            placement = placement_from_track(track)
            if placement is None:
                continue
            position_ecef_m = geodetic_to_ecef_m(
                placement.latitude_rad, placement.longitude_rad, placement.height_m
            )[0]
            if np.linalg.norm(position_ecef_m - origin_ecef_m) <= self.range_m:
                wanted[track.icao_address] = placement

        for icao_address in set(self._actors) - set(wanted):
            self.layers.remove_actor(self._actors.pop(icao_address))
            self._placements.pop(icao_address, None)

        for icao_address, placement in wanted.items():
            actor = self._actors.get(icao_address)
            if actor is None:
                actor = self._new_actor()
                self._actors[icao_address] = actor
                self.layers.place_actor(actor, placement)
            else:
                self.layers.move_actor(actor, placement)
            self._placements[icao_address] = placement
            actor.GetProperty().SetColor(
                *(FOCUS_AIRFRAME_COLOUR if icao_address == focus_icao else AIRFRAME_COLOUR)
            )

    def _new_actor(self) -> vtk.vtkActor:
        """An actor sharing the one airframe mesh."""
        actor = vtk.vtkActor()
        actor.SetMapper(self._mapper)
        actor.GetProperty().SetAmbient(0.35)
        return actor

    def update_for_camera(self, view: ViewGeometry) -> None:
        """Draw an airframe only once it is bigger than the symbol it replaces.

        Below that the symbol carries the information better - it is legible and
        it points along the track - so swapping at the crossover means neither
        representation is ever the worse one on screen.
        """
        drawn: set[str] = set()
        for icao_address, actor in self._actors.items():
            placement = self._placements[icao_address]
            position_ecef_m = geodetic_to_ecef_m(
                placement.latitude_rad, placement.longitude_rad, placement.height_m
            )[0]
            range_radii = float(np.linalg.norm(
                metres_to_radii(position_ecef_m) - view.camera_position_radii
            ))
            metres_per_pixel = view.radii_per_pixel_at_unit_range * range_radii
            apparent_length_px = metres_to_radii(self.length_m) / max(metres_per_pixel, 1.0e-30)
            # Plain bool, not numpy's: VTK rejects a numpy scalar here.
            is_drawn = bool(
                self.visible
                and icao_address != self.hidden_icao_address
                and apparent_length_px >= SYMBOL_LENGTH_PX
            )
            actor.SetVisibility(is_drawn)
            if is_drawn:
                drawn.add(icao_address)
        self.drawn_icao_addresses = frozenset(drawn)

    def set_visible(self, visible: bool) -> None:
        """Show or hide every airframe, following the traffic layer's toggle.

        Hiding takes effect at once; showing hands the decision back to the
        distance test on the next camera pass, so a hidden-then-shown airframe
        does not reappear at a range where it should still be a symbol.
        """
        self.visible = visible
        if not visible:
            for actor in self._actors.values():
                actor.SetVisibility(False)
            self.drawn_icao_addresses = frozenset()
