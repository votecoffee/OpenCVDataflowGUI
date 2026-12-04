"""Build a 16-bit image with bright and dark plateaus of known prominence."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "height_extrema.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    panel = np.full((80, 115), 28_000, np.uint16)
    for i, contrast in enumerate((1800, 2400, 3600)):
        x = 17 + 33 * i
        panel[17:23, x : x + 9] += contrast
        panel[50:55, x : x + 9] -= contrast
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the height fixture")
    (assets / "plate.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "plate",
            "Plateaus at three contrasts",
            [0, 0],
            path="assets/plate.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        for key, tool, title, top, settings in (
            ("peaks", "h_maxima", "Bright peaks", -96, {"height": 2400}),
            ("basins", "h_minima", "Dark basins", 180, {"depth": 2400}),
        ):
            add(f"skimage.{tool}", key, title, [334, top], shape="cross", **settings)
            view = f"{key}_count"
            add(
                "inspect.components",
                view,
                f"Count {title.lower()}",
                [680, top],
                min_area=1,
                expected_count=2,
                connectivity="4",
            )
            graph.connect("plate", "image", key, "image")
            graph.connect(key, "mask", view, "image")
        comment = add("layout.comment", "credit", "Height and depth in source units", [0, -260])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic panel by OpenCVDataflowGUI contributors (MIT). "
            "Both 2,400-unit cutoffs keep the middle and right plateaus."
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
