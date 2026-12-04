"""Build a 16-bit ramp with outliers and two rescaling branches."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "intensity_rescaling.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    ramp = np.repeat((10_000 + 80 * np.arange(100, dtype=np.uint16))[None, :], 100, axis=0)
    ramp[0], ramp[-1] = 0, 65_535
    ok, encoded = cv2.imencode(".png", ramp)
    if not ok:
        raise ValueError("Could not encode the 16-bit ramp")
    (assets / "ramp_with_outliers.png").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        source = add(
            "input.file",
            "ramp",
            "Load 16-bit ramp with outliers",
            [0, 0],
            path="assets/ramp_with_outliers.png",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        for key, title, top, mode in (
            ("extrema", "Stretch full image range", 0, "image"),
            ("percentile", "Stretch the middle 96%", 250, "percentile"),
        ):
            block = add(
                "skimage.rescale_intensity",
                key,
                title,
                [360, top],
                input_range=mode,
                output_depth="uint8",
            )
            block.exposed_inputs = ["image"]
            graph.connect(source.id, "image", block.id, "image")
        note = add("layout.comment", "credit", "Compare two ways to stretch contrast", [0, -275])
        note.node_size = "large"
        note.description = (
            "Original synthetic ramp by OpenCVDataflowGUI contributors (MIT). "
            "The first and last rows are extreme outliers. Compare the two output images "
            "and the range and clipping counts on their Info connectors."
        )
        validated = validate_graph(graph)
        if not validated["valid"]:
            raise ValueError(validated["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
