from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pyvista as pv

from globe_vis.cameras.derive import ViewGeometry
from globe_vis.scene.aircraft import AircraftActors
from globe_vis.scene.globe import build_wgs84_globe
from globe_vis.scene.graticule import MINOR_GRATICULE_DIVISIONS, FadedGraticule
from globe_vis.scene.layers import RenderLayers
from globe_vis.scene.traffic import TrafficGlyphs
from globe_vis.scene.trails import Trails

# Lifts the unlit side off pure black. There is no sun model and none is wanted,
# so the globe is deliberately flat-lit rather than day/night shaded.
GLOBE_AMBIENT = 0.35

# Black from orbit, daylight blue from inside the atmosphere. A flat colour
# rather than a sky dome: from an aircraft the sky fills the frame above the
# horizon and nothing in it carries information, so a gradient would cost a
# shader to say the same thing. Desaturated on purpose - amber traffic has to
# stay the brightest thing on screen.
SPACE_COLOUR = (0.0, 0.0, 0.0)
SKY_COLOUR = (0.38, 0.55, 0.72)


@dataclass
class GlobalScene:
    """Everything drawn, across both layers, kept together so callers hold one
    reference rather than tracking each actor.

    The globe, graticule, symbols and trails are layer 0 in scene units; the
    airframes are layer 1 in body-frame metres. `aircraft` is None when there is
    no local layer to put them on, which is how the off-screen tests run.
    """

    globe_actor: pv.Actor
    graticule: FadedGraticule
    traffic: TrafficGlyphs
    trails: Trails
    #: The finer subdivision of `graticule`, a separate actor so it toggles alone.
    minor_graticule: FadedGraticule | None = None
    aircraft: AircraftActors | None = None
    #: The globe layer's renderer, kept so a click can be projected into it.
    renderer: object | None = None
    #: The aircraft the camera is inside, drawn in neither form.
    hidden_icao_address: str | None = None
    #: Kept so the backdrop can change with the view.
    plotter: pv.Plotter | None = None
    inside_atmosphere: bool = False

    def set_inside_atmosphere(self, inside: bool) -> None:
        """Choose the backdrop: sky from an aircraft, space from orbit."""
        self.inside_atmosphere = inside
        if self.plotter is not None:
            self.plotter.set_background(SKY_COLOUR if inside else SPACE_COLOUR)

    def set_hidden_aircraft(self, icao_address: str | None) -> None:
        """Hide one aircraft entirely: the one the camera is sitting inside.

        Both representations go, not just the airframe. A symbol drawn at the
        camera's own position is worse than useless - it sits on the near plane
        and fills the view.
        """
        self.hidden_icao_address = icao_address
        if self.aircraft is not None:
            self.aircraft.hidden_icao_address = icao_address

    def pick_aircraft(self, x_px: float, y_px: float) -> str | None:
        """Which aircraft a click at these display pixels landed on, if any."""
        if self.renderer is None:
            return None
        return self.traffic.pick(self.renderer, x_px, y_px)

    def set_tracks(self, tracks, focus_icao: str | None = None) -> None:
        """Rebuild everything driven by track data. Called on each data update."""
        self.traffic.set_tracks(tracks, focus_icao)
        self.trails.set_tracks(tracks)
        if self.aircraft is not None:
            self.aircraft.set_tracks(tracks, focus_icao)

    def update_for_camera(self, view: ViewGeometry) -> None:
        """Recompute everything that depends on where the camera is.

        Separate from `set_tracks` because this runs on every mouse-move during a
        drag, while the track data only changes when a report arrives.

        Order matters: the airframes decide which aircraft are big enough to draw
        as geometry, and the symbols then stand down for exactly those.
        """
        self.graticule.update_for_camera(view)
        if self.minor_graticule is not None:
            self.minor_graticule.update_for_camera(view)
        self.trails.update_for_camera(view)

        suppressed: set[str] = set()
        if self.aircraft is not None:
            self.aircraft.update_for_camera(view)
            suppressed.update(self.aircraft.drawn_icao_addresses)
        if self.hidden_icao_address is not None:
            suppressed.add(self.hidden_icao_address)
        self.traffic.update_for_camera(view, suppressed_icao_addresses=frozenset(suppressed))

    def set_traffic_visible(self, visible: bool) -> None:
        """Show or hide aircraft, in whichever form they are being drawn."""
        self.traffic.set_visible(visible)
        if self.aircraft is not None:
            self.aircraft.set_visible(visible)


def add_global_scene(
    plotter: pv.Plotter,
    texture_path: Path | str,
    layers: RenderLayers | None = None,
    graticule_spacing_deg: float = 15.0,
) -> GlobalScene:
    """Add the textured ellipsoid, graticule and traffic to a plotter.

    Takes any plotter, including the Qt widget, so the scene knows nothing about
    which shell it is running inside.
    """
    plotter.set_background(SPACE_COLOUR)
    globe_actor = plotter.add_mesh(
        build_wgs84_globe(),
        texture=pv.read_texture(str(texture_path)),
        smooth_shading=True,
        ambient=GLOBE_AMBIENT,
    )
    graticule = FadedGraticule(plotter, spacing_deg=graticule_spacing_deg, base_alpha=0.30)
    # Subordinate to the major lines by alpha, and off until asked for: at global
    # zoom its lines are ~100 km apart, well under a pixel, so they would wash the
    # globe grey rather than tell anyone anything.
    minor_graticule = FadedGraticule(
        plotter,
        spacing_deg=graticule_spacing_deg / MINOR_GRATICULE_DIVISIONS,
        base_alpha=0.15,
        omit_spacing_deg=graticule_spacing_deg,
        visible=False,
    )
    # Trails before glyphs, so a glyph is never drawn under its own trail.
    trails = Trails(plotter)
    traffic = TrafficGlyphs(plotter)
    return GlobalScene(
        globe_actor=globe_actor,
        graticule=graticule,
        minor_graticule=minor_graticule,
        traffic=traffic,
        trails=trails,
        aircraft=AircraftActors(layers) if layers is not None else None,
        renderer=plotter.renderer,
        plotter=plotter,
    )
