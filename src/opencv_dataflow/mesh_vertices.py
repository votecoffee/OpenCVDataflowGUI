"""Expose triangle mesh vertex positions as a typed point cloud."""

import numpy as np

from .core import Port, Result
from .geometry3d_common import Tool3D, cloud_graphics
from .parameter_validation import ValidationError
from .pointclouds import PointCloud


class MeshVertices(Tool3D):
    type_id, title, subtype = "3d.mesh_vertices", "Mesh vertices to point cloud", "Point clouds"
    inputs = (Port("mesh", "mesh"),)
    outputs = (Port("cloud", "cloud"), Port("count", "number"))
    defaults = {"fallback_rgb": []}
    parameter_help = {
        "fallback_rgb": "Optional [red, green, blue] bytes for a mesh without vertex colors."
    }
    output_help = {"cloud": "Vertex positions and RGB on the mesh's original coordinate frame."}
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        color = p["fallback_rgb"]
        if not isinstance(color, list) or len(color) not in (0, 3) or any(
            type(value) is not int or not 0 <= value <= 255 for value in color
        ):
            raise ValidationError("Use three integer RGB bytes or an empty list", "fallback_rgb")

    def process(self, inputs):
        mesh = inputs["mesh"]
        colors = mesh.colors
        fallback = self.parameters["fallback_rgb"]
        if colors is not None:
            colors = colors.copy()
        elif fallback:
            colors = np.tile(np.asarray(fallback, dtype=np.uint8), (len(mesh.vertices), 1))
        cloud = PointCloud(mesh.vertices.copy(), mesh.units, mesh.frame, colors=colors)
        return Result(
            {"cloud": cloud, "count": len(cloud.points)},
            graphics=cloud_graphics(self, cloud),
            message=f"Converted {len(cloud.points)} mesh vertices",
        )
