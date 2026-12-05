"""Build a three-way ICP comparison using the existing MIT curved panel scans."""

from contextlib import closing
from os.path import relpath
from pathlib import Path

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parents[2] / "opencv tools/icp_registration/assets"


def build():
    registry = builtin_registry()
    with closing(Graph()) as graph:

        def add(type_id, key, position, **parameters):
            block = graph.add(registry.create(type_id, block_id=key, parameters=parameters))
            block.position = position
            return block

        for row, name in enumerate(("source", "target")):
            path = relpath(FIXTURE / f"curved_{name}.ply", HERE).replace("\\", "/")
            block = add("input.cloud", name, [0, 200 * row], path=path, track_source_rows=True)
            block.name = f"Load {name} scan"
        seed = add(
            "3d.pose",
            "seed",
            [0, 400],
            source_frame="source_scan",
            target_frame="target_scan",
            rvec=[0.0043, -0.003, 0.0058],
            translation=[0.0017, -0.0023, 0.0033],
        )
        seed.name = "Initial source-to-target pose"
        quality = {
            "correspondence_radius": 0.003,
            "minimum_source_overlap": 0.60,
            "minimum_target_overlap": 0.60,
            "maximum_inlier_rmse": 0.001,
        }
        for row, (key, kind, settings) in enumerate(
            (
                ("open3d_points", "open3d.icp", {"method": "point_to_point"}),
                ("open3d_planes", "open3d.icp", {"method": "point_to_plane"}),
                ("opencv_planes", "3d.icp", {"pyramid_levels": 1, "quality_checks": True}),
            )
        ):
            block = add(kind, key, [430, 250 * row], **quality, **settings)
            block.name = {
                "open3d_points": "Open3D point-to-point",
                "open3d_planes": "Open3D point-to-plane",
                "opencv_planes": "OpenCV point-to-plane",
            }[key]
            for name in ("source", "target"):
                graph.connect(name, "cloud", key, name)
            graph.connect(seed.id, "transform", key, "initial_pose")
        note = add("layout.comment", "attribution", [0, -320])
        note.name, note.node_size = "Known-pose local ICP comparison", "large"
        note.description = (
            "Original MIT curves from the OpenCVDataflowGUI ICP example. "
            "All three branches share a seed and a 3 mm verification radius. "
            "Open3D also uses that radius for its native correspondence search. "
            "Inspect each report for 288 reciprocal pairs and the accepted pose."
        )
        validation = validate_graph(graph)
        if not validation["valid"]:
            raise ValueError(validation["issues"])
        graph.save(HERE / "compare_icp.json")


if __name__ == "__main__":
    build()
