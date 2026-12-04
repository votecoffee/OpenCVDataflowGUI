"""Create a warped 16-bit panel and carry its inspection selection to the new grid."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "swirl_selection.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    y, x = np.mgrid[:96, :128]
    panel = (5000 + 350 * x + 150 * y).astype(np.uint16)
    panel[(x % 12 == 1) | (y % 12 == 1)] = 1400
    cv2.rectangle(panel, (63, 33), (83, 56), 62000, 2)
    cv2.circle(panel, (40, 63), 8, 56000, 2)
    ok, encoded = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the 16-bit panel")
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
            "Load 16-bit panel",
            [0, 50],
            path="assets/panel.png",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        region = add(
            "region.shape",
            "roi",
            "Mark source inspection area",
            [270, 270],
            rectangle=[63, 33, 21, 24],
        )
        warp = add(
            "skimage.swirl",
            "swirl",
            "Twist the panel",
            [270, -10],
            center=[61.5, 43.0],
            strength=3.1,
            radius=71.0,
            rotation_degrees=14.0,
            width=132,
            height=104,
            interpolation="nearest",
            border="constant",
            border_value=1200,
        )
        selection = add(
            "cv.remap_selection",
            "selection",
            "Carry the inspection area",
            [620, 110],
            interpolation="nearest",
            selection_sampling="nearest",
            border_value=1200,
        )
        selection.exposed_inputs = ["image", "map_x", "map_y", "region"]
        selection.exposed_outputs = ["image", "mask", "region", "report"]
        graph.connect(source.id, "image", region.id, "image")
        graph.connect(source.id, "image", warp.id, "image")
        graph.connect(source.id, "image", selection.id, "image")
        graph.connect(region.id, "region", selection.id, "region")
        for port in ("map_x", "map_y"):
            graph.connect(warp.id, port, selection.id, port)
        comment = add("layout.comment", "credit", "Follow a warped inspection area", [0, -260])
        comment.node_size = "large"
        comment.description = (
            "Original 16-bit panel by OpenCVDataflowGUI contributors (MIT). "
            "The source rectangle and its warped inspection outline cover the same feature. "
            "Change the twist or rotation to see how the outline follows the panel."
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
