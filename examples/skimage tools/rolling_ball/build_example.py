"""Generate a 16-bit inspection fixture with known lighting and defect locations."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def fixture():
    y, x = np.indices((96, 128))
    background = 12000 + 11 * x + 9 * y
    defects = np.zeros(background.shape, dtype=bool)
    for cx, cy, radius in [(38, 29, 5), (84, 55, 6), (97, 23, 4)]:
        defects |= (x - cx) ** 2 + (y - cy) ** 2 <= radius**2
    return (background + 3000 * defects).astype(np.uint16)


def build(output):
    assets = output / "assets"
    project = output / "rolling_ball.json"
    if assets.exists() or project.exists():
        raise FileExistsError("Choose an empty destination. Existing fixtures are preserved.")
    assets.mkdir(parents=True)
    ok, encoded = cv2.imencode(".png", fixture())
    if not ok:
        raise ValueError("Could not encode 16-bit fixture")
    (assets / "uneven_lighting.png").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, position, name, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.position, block.name = position, name
        return block

    try:
        add(
            "input.file",
            "source",
            [0, 0],
            "16-bit fixture",
            path="assets/uneven_lighting.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        add(
            "skimage.rolling_ball",
            "restore",
            [330, 0],
            "Estimate uneven background",
            kernel="ellipsoid",
            kernel_height=25,
            kernel_width=25,
            kernel_intensity=400.0,
        )
        add("cv.threshold", "raw", [690, -245], "Threshold raw image", value=13500.0)
        add("cv.threshold", "corrected", [690, 0], "Threshold corrected image", value=1000.0)
        comment = add("layout.comment", "credit", [0, -270], "Uneven lighting and bright defects")
        comment.node_size = "large"
        comment.description = (
            "Original fixture by OpenCVDataflowGUI contributors (MIT). Three bright spots "
            "sit on a sloped 16-bit background. Compare the raw threshold with a threshold "
            "on the signed residual."
        )
        graph.connect("source", "image", "restore", "image")
        graph.connect("source", "image", "raw", "image")
        graph.connect("restore", "image", "corrected", "image")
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
