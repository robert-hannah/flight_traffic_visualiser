from __future__ import annotations

import pyvista as pv
import vtk

from globe_vis.cameras.derive import LayerCamera
from globe_vis.geodesy.frames import GeodeticPlacement, NedFrame

GLOBE_LAYER = 0
LOCAL_LAYER = 1
LAYER_COUNT = 2


def write_camera(camera: vtk.vtkCamera, parameters: LayerCamera) -> None:
    """Write derived parameters to a vtkCamera."""
    camera.SetPosition(*parameters.position)
    camera.SetFocalPoint(*parameters.focal_point)
    camera.SetViewUp(*parameters.up)
    camera.SetViewAngle(parameters.vertical_fov_deg)
    camera.SetClippingRange(parameters.near, parameters.far)


class RenderLayers:
    """Two render layers over one window: the globe, and the local scene on top.

    WHY TWO LAYERS
        Airframe detail wants a near plane around 0.3 m and the horizon wants a
        far plane around 890 km. That ratio is 3e6, and a 24-bit depth buffer
        gives out somewhere past 1e5. Splitting the scene lets each layer carry a
        clip range it can actually resolve.

    WHY TWO WORLD FRAMES
        Layer 0 is in scene units about the earth's centre, where float32 vertex
        quantisation is 0.76 m - invisible on a globe, ruinous on a 37 m
        airliner. Layer 1 is in metres about a local NED origin, where the same
        quantisation is millimetres.

    LAYER 1 IS DRAWN UNCONDITIONALLY OVER LAYER 0
        Each layer clears depth but not colour, so nothing on layer 1 can ever be
        hidden by the globe. That is valid ONLY because everything on layer 1 is
        airborne and everything on layer 0 is ground or sky. It breaks the day
        terrain elevation is added and a mountain can occlude an aircraft.
    """

    def __init__(self, plotter: pv.Plotter, ned_frame: NedFrame | None = None):
        self.plotter = plotter
        # Layer 1's world frame. Rebasing it is a rotation as well as a
        # translation, so it is only ever replaced through `rebase`.
        self.ned_frame = ned_frame if ned_frame is not None else NedFrame(0.0, 0.0, 0.0)

        render_window = plotter.render_window
        render_window.SetNumberOfLayers(LAYER_COUNT)
        plotter.renderer.SetLayer(GLOBE_LAYER)

        self.local_renderer = vtk.vtkRenderer()
        self.local_renderer.SetLayer(LOCAL_LAYER)
        # The interactor drives layer 0 only; this camera is derived, never
        # manipulated, so leaving it interactive would let VTK fight the
        # controller for it.
        self.local_renderer.InteractiveOff()
        self.local_renderer.SetActiveCamera(vtk.vtkCamera())
        render_window.AddRenderer(self.local_renderer)

        # Geodetic pose per placed actor, so a rebase can rebuild every transform.
        self._placements: dict[object, GeodeticPlacement] = {}

    def add_actor(self, actor) -> None:
        """Put an actor on the local layer without placing it geographically.

        Geometry must be in body-frame metres with placement done by the actor's
        transform, never baked into points.
        """
        self.local_renderer.AddActor(actor)

    def place_actor(self, actor, placement: GeodeticPlacement) -> None:
        """Add an actor and pin it to a geodetic pose.

        The placement is remembered so a rebase can regenerate the transform:
        local coordinates are only meaningful against one frame, but a geodetic
        pose is absolute.
        """
        self.local_renderer.AddActor(actor)
        self._placements[actor] = placement
        self._apply_placement(actor, placement)

    def remove_actor(self, actor) -> None:
        """Take an actor off the layer and forget its placement."""
        self.local_renderer.RemoveActor(actor)
        self._placements.pop(actor, None)

    def move_actor(self, actor, placement: GeodeticPlacement) -> None:
        """Update an actor's geodetic pose, as a position report would."""
        self._placements[actor] = placement
        self._apply_placement(actor, placement)

    def _apply_placement(self, actor, placement: GeodeticPlacement) -> None:
        """Write one placement to an actor as a body-to-frame transform."""
        matrix = vtk.vtkMatrix4x4()
        matrix.DeepCopy(placement.matrix_in(self.ned_frame).ravel())
        actor.SetUserMatrix(matrix)

    def rebase(self, latitude_rad: float, longitude_rad: float, height_m: float = 0.0) -> None:
        """Move the local frame's origin and regenerate every actor transform.

        REBASE ON FOCUS CHANGE ONLY
            Not per frame, and not on a distance threshold. The camera follows an
            aircraft by moving the CAMERA, not the origin; precision is unaffected
            because VTK composes view times model in double precision and only
            downcasts the product, whose translation is the small camera-to-
            aircraft offset rather than the large aircraft-to-origin one.

        The basis rotates with the origin's latitude and longitude, so every
        placed actor needs a new rotation as well as a new position - which is
        why placements are stored geodetically rather than as local coordinates.
        """
        self.ned_frame = self.ned_frame.rebase(latitude_rad, longitude_rad, height_m)
        for actor, placement in self._placements.items():
            self._apply_placement(actor, placement)

    def apply_cameras(self, globe_camera: LayerCamera, local_camera: LayerCamera) -> None:
        """Write both layers' cameras from one derived pair.

        The single point where layer cameras are written, which is what makes it
        possible to reason about the two staying in agreement.
        """
        write_camera(self.plotter.renderer.GetActiveCamera(), globe_camera)
        write_camera(self.local_renderer.GetActiveCamera(), local_camera)
        # VTK re-clamps a near plane it considers too close unless told not to.
        self.plotter.renderer.SetNearClippingPlaneTolerance(1.0e-6)
        self.local_renderer.SetNearClippingPlaneTolerance(1.0e-6)
