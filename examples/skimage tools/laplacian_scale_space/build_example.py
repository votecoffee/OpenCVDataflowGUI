"""Build a 16-bit panel with features at several spatial scales."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "laplacian_scale_space.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    y, x = np.mgrid[:97, :129]
    panel = (11500 + 45 * x + 24 * y).astype(np.uint16)
    panel[26:74, 43:97] += 20000
    panel[41:62, 65:69] -= 21000
    panel[13:81, 20:22] += 35000
    cv2.circle(panel, (109, 67), 9, 44000, 2)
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
            "Load 16-bit detail panel",
            [0, 0],
            path="assets/panel.png",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        pyramid = add(
            "skimage.pyramid_laplacian",
            "pyramid",
            "Build four signed bands",
            [290, 0],
            downscale=1.7,
            levels=4,
            sample_mode="float_raw",
        )
        graph.connect(source.id, "image", pyramid.id, "image")
        for index, top in ((0, -100), (2, 170)):
            band = add(
                "cv.pyramid_level",
                f"level_{index}",
                f"View level {index} detail",
                [600, top],
                level=str(index),
            )
            graph.connect(pyramid.id, "images", band.id, "images")
        stats = add(
            "cv.image_statistics",
            "stats",
            "Measure signed level 2",
            [900, 170],
            statistic="minimum",
        )
        stats.input_levels = {"image": "2"}
        stats.exposed_inputs = ["image"]
        stats.exposed_outputs = ["summary", "value"]
        graph.connect(pyramid.id, "images", stats.id, "image")
        comment = add("layout.comment", "credit", "Compare detail across scales", [0, -260])
        comment.node_size = "large"
        comment.description = (
            "Original 16-bit fixture by OpenCVDataflowGUI contributors (MIT). "
            "Compare a thin bright strip, a dark slot, and a larger panel boundary at "
            "full resolution and level 2. The signed previews use gray for zero."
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
