"""Build a sparse-view SART graph and its synthetic floating-point phantom."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "sart_reconstruction.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    phantom = np.zeros((64, 64), np.float32)
    cv2.ellipse(phantom, (31, 31), (21, 15), 23, 0, 360, 9000.0, -1)
    cv2.circle(phantom, (33, 30), 7, 21000.0, -1)
    cv2.ellipse(phantom, (19, 33), (5, 4), -21, 0, 360, 4200.0, -1)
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
            "Sample 30 projections",
            [305, 235],
            circle_crop=True,
            angle_step=6,
            maximum_peaks=0,
        )
        forward.exposed_outputs = ["projection", "preview", "axes"]
        inverse = add(
            "skimage.iradon_sart",
            "sart",
            "Reconstruct in four passes",
            [646, 235],
            iterations=4,
            clip=[0.0, 25000.0],
        )
        inverse.exposed_inputs = ["sinogram"]
        inverse.exposed_outputs = ["image", "support_mask", "reprojection", "residual", "info"]
        compare = add(
            "inspect.image_quality",
            "error",
            "Check phantom RMSE",
            [965, 0],
            metric="rmse",
            check_threshold=True,
            threshold=850.0,
        )
        compare.exposed_inputs = ["image_a", "image_b", "mask"]
        graph.connect(source.id, "image", forward.id, "image")
        graph.connect(forward.id, "projection", inverse.id, "sinogram")
        graph.connect(source.id, "image", compare.id, "image_a")
        graph.connect(inverse.id, "image", compare.id, "image_b")
        graph.connect(inverse.id, "support_mask", compare.id, "mask")
        comment = add("layout.comment", "credit", "Sparse-view reconstruction", [0, -250])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic phantom by OpenCVDataflowGUI contributors (MIT). "
            "Sample 30 projections, reconstruct in four passes and compare the recovered "
            "image with the known phantom inside its circular support."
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
