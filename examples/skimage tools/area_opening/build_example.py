"""Build a test plate and a project that shares one max-tree between two openings."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "area_opening.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    panel = np.full((80, 118), 9000, np.uint16)
    panel[15:66, 14:105] = 19400
    panel[25:27, 25:28] = 36000
    panel[32:35, 40:44] = 42500
    panel[47:48, 55:75] = 39000
    panel[52:57, 84:89] = 48000
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the area opening fixture")
    (assets / "plate.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "panel",
            "Four bright features",
            [0, 0],
            path="assets/plate.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        add("skimage.max_tree", "tree", "Build one bright tree", [330, -125], connectivity="4")
        graph.connect("panel", "image", "tree", "image")
        for key, threshold, top in (("opening_12", 12, -55), ("opening_21", 21, 217)):
            add(
                "skimage.area_opening",
                key,
                f"Keep areas of {threshold} or more",
                [659, top],
                area_threshold=threshold,
                connectivity="4",
            )
            graph.connect("panel", "image", key, "image")
            graph.connect("tree", "tree", key, "tree")
        comment = add("layout.comment", "credit", "Reuse a tree across area settings", [0, -290])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit image by OpenCVDataflowGUI contributors (MIT). "
            "The bright features have areas of 6, 12, 20, and 25 pixels."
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
