"""Generate a deterministic SCRFD-shaped test model and example graph."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def fixture_model():
    """Emit preset candidates, including one centered in the bottom padding."""
    heads = [[], [], []]
    for stride in (8, 16, 32):
        side = 128 // stride
        count = side**2 * 2
        scores, boxes, points = (np.zeros((count, n), np.float32) for n in (1, 4, 10))
        if stride == 8:
            face, padding = 2 * (4 * side + 8), 2 * (12 * side + 8)
            scores[[face, padding], 0] = (0.9, 0.95)
            boxes[[face, padding]] = (2.0, 2.0, 2.0, 2.0)
            points[face] = (-0.9, -0.5, 0.9, -0.5, 0, 0, -0.65, 0.8, 0.65, 0.8)
        for group, head in zip(heads, (scores, boxes, points), strict=True):
            group.append(head)
    tensors = [
        numpy_helper.from_array(head, name=f"head_{index}")
        for index, head in enumerate(head for group in heads for head in group)
    ]
    graph = helper.make_graph(
        [],
        "SCRFD_geometry_fixture",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 128, 128])],
        [helper.make_tensor_value_info(t.name, TensorProto.FLOAT, t.dims) for t in tensors],
        initializer=tensors,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
        producer_name="OpenCVDataflowGUI",
    )
    onnx.checker.check_model(model)
    return model


def build(folder):
    project = folder / "insightface_scrfd.json"
    assets = folder / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a new destination for the fixture")
    assets.mkdir(parents=True)
    model = assets / "scrfd_geometry.onnx"
    onnx.save(fixture_model(), model)
    chart = np.full((81, 160, 3), (55, 40, 30), np.uint8)
    cv2.ellipse(chart, (80, 41), (19, 23), 0, 0, 360, (170, 198, 230), -1)
    for x in (71, 89):
        cv2.circle(chart, (x, 35), 2, (40, 56, 80), -1)
    cv2.circle(chart, (80, 40), 2, (95, 116, 154), -1)
    cv2.ellipse(chart, (80, 46), (7, 4), 0, 0, 180, (52, 76, 120), 2)
    if not cv2.imwrite(str(assets / "scrfd_chart.png"), chart):
        raise OSError("Could not write the SCRFD chart")
    graph, registry = Graph(), builtin_registry()
    try:
        image = graph.add(
            registry.create(
                "input.file",
                block_id="source",
                parameters={
                    "path": "assets/scrfd_chart.png",
                    "path_base": "project",
                },
            )
        )
        image.name, image.position = "Load test chart", [0, 80]
        detect = graph.add(
            registry.create(
                "ml.insightface_detect",
                block_id="detect",
                parameters={
                    "model_path": "assets/scrfd_geometry.onnx",
                    "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                },
            )
        )
        detect.name, detect.position = "Verify SCRFD geometry", [320, 80]
        graph.connect(image.id, "image", detect.id, "image")
        note = graph.add(registry.create("layout.comment", block_id="note"))
        note.name, note.position, note.node_size = "SCRFD geometry test", [0, -145], "large"
        note.description = (
            "Original MIT chart and test model. The preset model outputs verify the "
            "CPU provider, coordinate mapping, padding rejection, and landmark overlay."
        )
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise ValueError(checked["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
