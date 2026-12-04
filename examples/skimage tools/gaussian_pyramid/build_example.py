"""Measure a centered target at a fractional Gaussian pyramid level."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "gaussian_pyramid.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    y, x = np.mgrid[:65, :97]
    panel = (30 + (np.abs(x - 48) + np.abs(y - 32)) % 17).astype(np.uint8)
    panel[(np.abs(x - 48) <= 19) & (np.abs(y - 32) <= 13)] = 224
    ok, encoded = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the odd-sized panel")
    (assets / "panel.png").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.file",
            "panel",
            "Load 97 × 65 panel",
            [0, 0],
            path="assets/panel.png",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        pyramid = add(
            "skimage.pyramid_gaussian",
            "pyramid",
            "Build four levels at 1.6×",
            [290, 0],
            downscale=1.6,
            levels=4,
        )
        threshold = add("cv.threshold", "threshold", "Threshold level 2", [590, 0], value=125)
        threshold.input_levels = {"image": "2"}
        threshold.exposed_inputs = ["image"]
        components = add(
            "inspect.components",
            "component",
            "Measure the centroid",
            [875, 0],
            min_area=5,
            expected_count=1,
        )
        components.exposed_inputs = ["image"]
        components.exposed_outputs = ["overlay", "centroids", "count"]
        payload = add("core.read_payload", "payload", "Read level coordinates", [1160, 0])
        mapped = add("cv.transform_points", "mapped", "Map centroid to level 0", [1450, 0])
        graph.connect(source.id, "image", pyramid.id, "image")
        graph.connect(pyramid.id, "images", threshold.id, "image")
        graph.connect(threshold.id, "image", components.id, "image")
        graph.connect(components.id, "centroids", payload.id, "value")
        graph.connect(payload.id, "value", mapped.id, "points")
        graph.connect(payload.id, "transform", mapped.id, "transform")
        comment = add("layout.comment", "credit", "Measure on a smaller grid", [0, -245])
        comment.node_size = "large"
        comment.description = (
            "Original panel by OpenCVDataflowGUI contributors (MIT). "
            "The rectangle is centered at X 48, Y 32 in the 97 × 65 source. "
            "Measure it at level 2 and use the attached transform to recover source pixels."
        )
        check = validate_graph(graph)
        if not check["valid"]:
            raise ValueError(check["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
