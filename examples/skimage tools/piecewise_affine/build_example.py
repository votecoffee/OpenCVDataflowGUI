"""Create a 16-bit panel and a five-landmark piecewise affine registration."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "piecewise_affine.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    y, x = np.mgrid[:76, :92]
    panel = (12000 + 320 * x + 170 * y).astype(np.uint16)
    panel[(x % 10 == 4) | (y % 8 == 4)] = 3200
    cv2.circle(panel, (55, 38), 6, 61000, 2)
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the 16-bit panel")
    (assets / "panel.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.file",
            "panel",
            "Load 16-bit panel",
            [0, 0],
            path="assets/panel.png",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        fit = add(
            "skimage.piecewise_affine",
            "fit",
            "Register five landmarks",
            [310, 165],
            width=106,
            height=86,
            source_points=[[4, 4], [84, 4], [84, 68], [4, 68], [55, 38]],
            target_points=[[12, 10], [92, 10], [92, 74], [12, 74], [52, 42]],
            border_value=2000,
        )
        fit.exposed_inputs = ["image"]
        replay = add("cv.remap", "replay", "Replay fitted coordinates", [650, 0], border_value=2000)
        graph.connect(source.id, "image", fit.id, "image")
        graph.connect(source.id, "image", replay.id, "image")
        graph.connect(fit.id, "map_x", replay.id, "map_x")
        graph.connect(fit.id, "map_y", replay.id, "map_y")
        comment = add("layout.comment", "credit", "Landmark-based panel registration", [0, -260])
        comment.node_size = "large"
        comment.description = (
            "Original 16-bit fixture by OpenCVDataflowGUI contributors (MIT). "
            "Four corners define the inspection area and a displaced center creates local "
            "deformation. Map X and Map Y reproduce the warp in an ordinary Remap block."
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
