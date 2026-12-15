"""Build the offline robot-base landmark measurement ToolBlock and replay."""

import math
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 160, 120
PIXELS = [[40, 40], [120, 44], [80, 100]]
NOMINAL_MM = [[480, -470, 710], [470, -470, 910], [330, -470, 810]]
CASES = {
    "nominal": (None, "All three landmarks are present and fit their nominal positions."),
    "displaced": ("measured_tolerance_below_minimum", "Landmark 2 is 8 mm deeper."),
    "missing": ("insufficient_valid_depth_points", "Landmark 3 has no return."),
}


def make_depth_images(directory):
    directory.mkdir(exist_ok=True)
    nominal = np.full((HEIGHT, WIDTH), 700, dtype=np.uint16)
    for x, y in PIXELS:
        nominal[y - 4 : y + 5, x - 4 : x + 5] = 600
    displaced, missing = nominal.copy(), nominal.copy()
    x, y = PIXELS[1]
    displaced[y - 4 : y + 5, x - 4 : x + 5] = 608
    x, y = PIXELS[2]
    missing[y - 4 : y + 5, x - 4 : x + 5] = 0
    for name, image in zip(CASES, (nominal, displaced, missing), strict=True):
        path = directory / f"{name}.png"
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Cannot write fixture {path}")


def add(graph, registry, kind, node_id, title, position, **parameters):
    node = registry.create(kind, block_id=node_id, parameters=parameters)
    node.name, node.position = title, list(position)
    return graph.add(node)


def measurement_toolblock(registry):
    graph = Graph()
    sample = add(
        graph,
        registry,
        "3d.backproject_depth_pixels",
        "sample",
        "Sample landmarks in camera",
        (0, 0),
        pixel_points=PIXELS,
        pixel_sampling="integer",
        output_units="mm",
        minimum_valid_fraction=1.0,
    )
    sample.exposed_inputs = ["depth", "camera"]
    sample.exposed_outputs = ["cloud", "report", "result_graphics"]
    pose = add(
        graph,
        registry,
        "3d.compose",
        "pose",
        "Camera to flange to robot base",
        (0, 255),
    )
    align = add(
        graph,
        registry,
        "3d.cloud_transform",
        "align",
        "Express measured XYZ in robot base",
        (335, 0),
    )
    compare = add(
        graph,
        registry,
        "3d.cloud_compare",
        "compare",
        "Compare with taught base landmarks",
        (680, 0),
        correspondence_radius_m=0.025,
        distance_tolerance_m=0.002,
        minimum_measured_overlap=1.0,
        minimum_reference_overlap=1.0,
    )
    compare.exposed_outputs = ["report", "measured_pairs", "missing_reference"]
    graph.connect(sample.id, "cloud", align.id, "cloud")
    graph.connect(pose.id, "transform", align.id, "transform")
    graph.connect(align.id, "cloud", compare.id, "measured")
    tool = ToolBlock(
        graph,
        {
            "depth": Binding(sample.id, "depth"),
            "camera": Binding(sample.id, "camera"),
            "camera_to_flange": Binding(pose.id, "first"),
            "flange_to_base": Binding(pose.id, "second"),
            "nominal": Binding(compare.id, "reference"),
        },
        {
            "base_cloud": Binding(align.id, "cloud"),
            "camera_to_base": Binding(pose.id, "transform"),
            "sample_report": Binding(sample.id, "report"),
            "comparison": Binding(compare.id, "report"),
            "pairs": Binding(compare.id, "measured_pairs"),
            "sample_graphics": Binding(sample.id, "result_graphics"),
        },
        parameter_bindings={
            "landmark_pixels": ParameterBinding(sample.id, "pixel_points"),
            "tolerance_m": ParameterBinding(compare.id, "distance_tolerance_m"),
            "search_radius_m": ParameterBinding(compare.id, "correspondence_radius_m"),
        },
        block_id="measurement",
    )
    tool.name = "Measure landmarks in robot base"
    tool.description = (
        "Backproject held-pose depth landmarks and verify their taught base positions."
    )
    tool.position = [650, 120]
    tool.preview_output = "base_cloud"
    return tool


def main():
    make_depth_images(HERE / "assets")
    graph, registry = Graph(), make_registry()
    graph.bind_project_dir(HERE)
    replay = add(
        graph,
        registry,
        "input.file",
        "replay",
        "Replay uint16 depth captures",
        (0, 0),
        path_base="project",
        source_mode="files",
        color_format="gray",
        pixel_depth="uint16",
        paths=[f"assets/{name}.png" for name in CASES],
    )
    depth = add(
        graph,
        registry,
        "3d.normalize_depth",
        "depth",
        "Decode one millimeter per count",
        (320, 0),
        meters_per_code=0.001,
        display_max_m=0.8,
    )
    camera = add(
        graph,
        registry,
        "3d.camera",
        "camera",
        "Depth camera intrinsics",
        (320, 190),
        fx=240.0,
        fy=240.0,
        cx=80.0,
        cy=60.0,
        width=WIDTH,
        height=HEIGHT,
        frame="camera_optical",
        units="mm",
    )
    mount = add(
        graph,
        registry,
        "3d.pose",
        "mount",
        "Taught camera to flange",
        (320, 365),
        rvec=[0.0, 0.0, math.pi / 2],
        translation=[30, -40, 70],
        source_frame="camera_optical",
        target_frame="flange",
        units="mm",
    )
    flange = add(
        graph,
        registry,
        "3d.pose",
        "flange",
        "Recorded flange to robot base",
        (320, 540),
        rvec=[math.pi / 2, 0.0, 0.0],
        translation=[400, 200, 850],
        source_frame="flange",
        target_frame="robot_base",
        units="mm",
    )
    nominal = add(
        graph,
        registry,
        "3d.points",
        "nominal",
        "Nominal base XYZ",
        (320, 720),
        points=NOMINAL_MM,
        frame="robot_base",
        units="mm",
    )
    measurement = graph.add(measurement_toolblock(registry))
    judgment = add(
        graph,
        registry,
        "inspect.final_judgment",
        "judgment",
        "Final landmark judgment",
        (1000, 120),
    )
    note = add(
        graph, registry, "layout.comment", "note", "Synthetic stopped-position fixture", (0, 300)
    )
    note.description = (
        "All captures use one supplied flange pose and a taught camera mount. "
        "The graph has no live camera, robot connection, or motion output."
    )
    replay.exposed_outputs = ["image"]
    depth.exposed_outputs = ["depth"]
    nominal.exposed_outputs = ["cloud"]
    measurement.exposed_outputs = [
        "base_cloud",
        "camera_to_base",
        "sample_report",
        "comparison",
        "pairs",
    ]
    for source, out, target, inp in (
        (replay, "image", depth, "samples"),
        (depth, "depth", measurement, "depth"),
        (camera, "camera", measurement, "camera"),
        (mount, "transform", measurement, "camera_to_flange"),
        (flange, "transform", measurement, "flange_to_base"),
        (nominal, "cloud", measurement, "nominal"),
        (measurement, "comparison", judgment, "value"),
    ):
        graph.connect(source.id, out, target.id, inp)
    graph.validation_sets = [
        {
            "id": "robot_base_landmarks",
            "name": "Robot-base landmark controls",
            "source": replay.id,
            "judgment": judgment.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": name,
                    "path": f"assets/{name}.png",
                    "notes": details,
                    "expectation": "must_fail" if reason else "must_pass",
                    **({"preferred_fail_reason": reason} if reason else {}),
                }
                for name, (reason, details) in CASES.items()
            ],
        }
    ]
    graph.save(HERE / "robot_frame_measurement.json")
    (HERE / "toolblocks").mkdir(exist_ok=True)
    measurement.export(HERE / "toolblocks" / "robot_frame_measurement.toolblock.json")


if __name__ == "__main__":
    main()
