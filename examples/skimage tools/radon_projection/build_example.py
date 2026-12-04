"""Compare forward projections of a two-material square phantom."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "radon_projection.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    phantom = np.zeros((96, 96), np.uint16)
    phantom[16:56, 30:48] = 2400
    phantom[52:72, 53:78] = 4600
    ok, encoded = cv2.imencode(".png", phantom)
    if not ok:
        raise ValueError("Could not encode phantom")
    (assets / "phantom.png").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.file",
            "phantom",
            "Load 16-bit phantom",
            [0, 0],
            path="assets/phantom.png",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        for kind, key, title, top in (
            ("skimage.radon", "skimage", "scikit-image forward projection", 0),
            ("inspect.radon_projection", "opencv", "OpenCV forward projection", 280),
        ):
            block = add(kind, key, title, [335, top], angle_step=3.0, maximum_peaks=0)
            block.exposed_inputs = ["image"]
            block.exposed_outputs = ["projection", "preview", "axes"]
            block.preview_output = "preview"
            graph.connect(source.id, "image", block.id, "image")
        comment = add("layout.comment", "credit", "Compare forward Radon projections", [0, -260])
        comment.node_size = "large"
        comment.description = (
            "Original phantom by OpenCVDataflowGUI contributors (MIT). "
            "At 0 and 90 degrees, the projections are column and reversed row sums. "
            "Use the axis records to locate these samples in either sinogram."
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
