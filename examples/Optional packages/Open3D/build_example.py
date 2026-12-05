"""Build the original colored-plane sampling and normal-estimation example."""

from contextlib import closing
from pathlib import Path

import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.cloud_io import write_cloud
from opencv_dataflow.core import Graph
from opencv_dataflow.pointclouds import PointCloud

HERE = Path(__file__).resolve().parent


def build():
    fixture = HERE / "assets/plane.ply"
    fixture.parent.mkdir(exist_ok=True)
    with closing(Graph()) as graph:
        registry = builtin_registry()
        xy = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5)), axis=-1).reshape(-1, 2)
        points = np.column_stack((np.repeat(xy + 0.5, 2, axis=0), np.full(162, 10.0)))
        points[:, 0] += np.tile([-0.125, 0.125], 81)
        colors = np.tile([[24, 72, 120], [72, 144, 192]], (81, 1))
        if not fixture.exists():
            write_cloud(
                fixture,
                PointCloud(
                    points,
                    "mm",
                    "fixture",
                    colors=colors,
                    attributes={"intensity": np.tile([4.0, 8.0], 81)},
                ),
            )
        specs = (
            (
                "source",
                "input.cloud",
                [0, 0],
                {"path": "assets/plane.ply", "track_source_rows": True},
            ),
            (
                "sample",
                "open3d.voxel_cloud",
                [330, 0],
                {"voxel_size": 1.0, "grid_alignment": "frame_origin"},
            ),
            (
                "normals",
                "open3d.cloud_normals",
                [660, 0],
                {
                    "search": "hybrid",
                    "radius": 1.6,
                    "neighbors": 12,
                    "orientation": "viewpoint",
                    "orientation_reference": [0, 0, 30],
                },
            ),
            ("measure", "3d.cloud_measure", [990, 0], {}),
            ("attribution", "layout.comment", [0, -230], {}),
        )
        for name, type_id, position, settings in specs:
            block = graph.add(registry.create(type_id, block_id=name, parameters=settings))
            block.position = position
        graph.blocks["sample"].exposed_outputs.append("voxel_counts")
        note = graph.blocks["attribution"]
        note.name = "Colored plane in millimetres"
        note.node_size = "large"
        note.description = (
            "Original MIT fixture by OpenCVDataflowGUI contributors. Two points per voxel "
            "produce 81 centroids. Normals should face the viewpoint above the plane. "
            "Select Sample or Normals to inspect its preview and report."
        )
        graph.connect("source", "cloud", "sample", "cloud")
        graph.connect("sample", "cloud", "normals", "cloud")
        graph.connect("normals", "cloud", "measure", "cloud")
        graph.save(HERE / "voxel_and_normals.json")


if __name__ == "__main__":
    build()
