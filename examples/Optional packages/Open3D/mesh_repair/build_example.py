"""Build an original box fixture with duplicate faces and broken winding."""

from contextlib import closing
from pathlib import Path

import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.meshes import TriangleMesh, write_mesh_ply

HERE = Path(__file__).resolve().parent


def build():
    path = HERE / "assets/damaged_box.ply"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        vertices = [
            [0, 0, 0],
            [4, 0, 0],
            [4, 3, 0],
            [0, 3, 0],
            [0, 0, 2],
            [4, 0, 2],
            [4, 3, 2],
            [0, 3, 2],
            [2, 0, 0],
            [9, 9, 9],
        ]
        faces = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 6, 2],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
            [0, 3, 2],
            [0, 2, 3],
            [0, 1, 8],
        ]
        mesh = TriangleMesh(
            vertices,
            faces,
            "mm",
            "fixture",
            colors=np.arange(30, dtype=np.uint8).reshape(10, 3) * 8,
            texcoords=np.asarray(vertices)[:, :2] / [4, 3],
        )
        write_mesh_ply(path, mesh)

    registry = builtin_registry()
    with closing(Graph()) as graph:
        for key, type_id, position, settings in (
            ("source", "input.mesh", [0, 0], {"path": "assets/damaged_box.ply"}),
            ("repair", "open3d.mesh_repair", [360, 0], {}),
            (
                "verify",
                "3d.mesh_inspect",
                [720, 0],
                {
                    "require_closed": True,
                    "require_volume": True,
                },
            ),
            ("attribution", "layout.comment", [0, -230], {}),
        ):
            block = graph.add(registry.create(type_id, block_id=key, parameters=settings))
            block.position = position
        note = graph.blocks["attribution"]
        note.name, note.node_size = "Repair and measure a closed box", "large"
        note.description = (
            "Original MIT fixture by OpenCVDataflowGUI contributors. Clean two duplicate "
            "faces and one zero-area face, fix winding and recompute normals. The topology "
            "block should report a closed box with 52 mm² of area and 24 mm³ of volume."
        )
        graph.blocks["repair"].exposed_outputs.append("index_map")
        graph.connect("source", "mesh", "repair", "mesh")
        graph.connect("repair", "mesh", "verify", "mesh")
        validation = validate_graph(graph)
        if not validation["valid"]:
            raise ValueError(validation["issues"])
        graph.save(HERE / "repair_box.json")


if __name__ == "__main__":
    build()
