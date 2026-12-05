"""Build the original mesh cleanup example and its attributed panel fixture."""

from contextlib import closing
from pathlib import Path

import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.meshes import TriangleMesh, write_mesh_ply

HERE = Path(__file__).resolve().parent


def fixture():
    vertices = [
        [0, 0, 0],
        [20, 0, 0],
        [20, 10, 0],
        [0, 10, 0],
        [26, 0, 2],
        [28, 0, 2],
        [28, 2, 2],
        [26, 2, 2],
        [27, 1, 2],
        [-2, 0, 0],
        [0, -2, 0],
        [90, 90, 0],
    ]
    faces = [
        [0, 1, 2],
        [0, 2, 3],
        [4, 5, 8],
        [5, 6, 8],
        [6, 7, 8],
        [7, 4, 8],
        [0, 9, 10],
    ]
    colors = [[32, 150, 230]] * 4 + [[210, 145, 30]] * 5 + [[250, 65, 30]] * 3
    return TriangleMesh(
        vertices,
        faces,
        "mm",
        "fixture",
        normals=np.tile([0.0, 0.0, 1.0], (len(vertices), 1)),
        colors=colors,
        texcoords=np.asarray(vertices)[:, :2] / 10,
    )


def build():
    source = HERE / "assets/panel_with_debris.ply"
    source.parent.mkdir(exist_ok=True)
    if not source.exists():
        write_mesh_ply(source, fixture())
    registry = builtin_registry()
    with closing(Graph()) as graph:
        for key, type_id, position, parameters in (
            ("source", "input.mesh", (0, 0), {"path": "assets/panel_with_debris.ply"}),
            (
                "cleanup",
                "open3d.mesh_components",
                (345, 0),
                {
                    "selection": "thresholds",
                    "minimum_faces": 2,
                    "minimum_area": 20.0,
                },
            ),
            ("inspect", "3d.mesh_inspect", (690, 0), {}),
            ("attribution", "layout.comment", (0, -215), {}),
        ):
            block = graph.add(registry.create(type_id, block_id=key, parameters=parameters))
            block.position = list(position)
        note = graph.blocks["attribution"]
        note.name, note.node_size = "Remove islands from a reconstructed mesh", "large"
        note.description = (
            "Original MIT panel fixture by OpenCVDataflowGUI contributors. Clean up a mesh "
            "with three edge-connected components and verify that only the 200 mm² panel "
            "remains. Orange edges mark the discarded components."
        )
        graph.blocks["cleanup"].exposed_outputs.extend(("components", "index_map"))
        graph.connect("source", "mesh", "cleanup", "mesh")
        graph.connect("cleanup", "mesh", "inspect", "mesh")
        validation = validate_graph(graph)
        if not validation["valid"]:
            raise ValueError(validation["issues"])
        graph.save(HERE / "remove_mesh_fragments.json")


if __name__ == "__main__":
    build()
