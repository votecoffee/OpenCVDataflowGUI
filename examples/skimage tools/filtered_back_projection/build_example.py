"""Build a phantom, sample its sinogram, and measure reconstruction error."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "filtered_back_projection.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    phantom = np.zeros((96, 96), np.float32)
    cv2.ellipse(phantom, (44, 47), (29, 21), 18, 0, 360, 9000.0, -1)
    cv2.circle(phantom, (48, 45), 9, 23000.0, -1)
    cv2.ellipse(phantom, (25, 49), (8, 5), -22, 0, 360, 3500.0, -1)
    ok, encoded = cv2.imencode(".tiff", phantom)
    if not ok:
        raise ValueError("Could not encode floating-point phantom")
    (assets / "phantom.tiff").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.file",
            "phantom",
            "Load reference phantom",
            [0, 0],
            path="assets/phantom.tiff",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        forward = add(
            "skimage.radon",
            "radon",
            "Sample 180 projections",
            [305, 235],
            circle_crop=True,
            maximum_peaks=0,
        )
        forward.exposed_inputs = ["image"]
        forward.exposed_outputs = ["projection", "preview", "axes"]
        inverse = add("skimage.iradon", "reconstruct", "Reconstruct with ramp filter", [646, 235])
        inverse.exposed_inputs = ["sinogram"]
        compare = add(
            "inspect.image_quality",
            "error",
            "Check phantom RMSE",
            [965, 0],
            metric="rmse",
            check_threshold=True,
            threshold=700.0,
        )
        compare.exposed_inputs = ["image_a", "image_b", "mask"]
        graph.connect(source.id, "image", forward.id, "image")
        graph.connect(forward.id, "projection", inverse.id, "sinogram")
        graph.connect(source.id, "image", compare.id, "image_a")
        graph.connect(inverse.id, "image", compare.id, "image_b")
        graph.connect(inverse.id, "support_mask", compare.id, "mask")
        comment = add("layout.comment", "credit", "Reconstruct and measure the phantom", [0, -250])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic phantom by OpenCVDataflowGUI contributors (MIT). "
            "Reconstruct from 180 angles, then compare the raw samples to the source "
            "inside the circular support."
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
