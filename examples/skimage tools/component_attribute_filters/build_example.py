"""Build a 16-bit panel for comparing area and bounding-box filters."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "component_attribute_filters.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    panel = np.full((72, 112), 23000, np.uint16)
    for top, intensity in ((15, 8100), (47, 48400)):
        panel[top : top + 2, 15:18] = intensity
        panel[top : top + 4, 35:39] = intensity
        panel[top, 54:72] = intensity
        panel[top, 86:94] = intensity
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the component filter fixture")
    (assets / "panel.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "panel",
            "16-bit inspection panel",
            [0, 100],
            path="assets/panel.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        for polarity, y in (("dark", -55), ("bright", 366)):
            tree = f"{polarity}_tree"
            add("skimage.max_tree", tree, f"Build {polarity} tree", [332, y], polarity=polarity)
            graph.connect("panel", "image", tree, "image")
        for key, title, top, tree, threshold in (
            (
                "area_closing",
                "Fill dark features under 19 pixels",
                -154,
                "dark_tree",
                {"area_threshold": 19},
            ),
            (
                "diameter_closing",
                "Keep long dark features",
                105,
                "dark_tree",
                {"diameter_threshold": 8},
            ),
            (
                "diameter_opening",
                "Keep long bright features",
                366,
                "bright_tree",
                {"diameter_threshold": 8},
            ),
        ):
            add(f"skimage.{key}", key, title, [672, top], **threshold)
            graph.connect("panel", "image", key, "image")
            graph.connect(tree, "tree", key, "tree")
        comment = add("layout.comment", "credit", "Compare area and extent", [0, -250])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit image by OpenCVDataflowGUI contributors (MIT). "
            "Each row contains a 2×3 pit or bump, a 4×4 square, and 1-pixel-wide streaks "
            "that are 18 and 8 pixels long."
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
