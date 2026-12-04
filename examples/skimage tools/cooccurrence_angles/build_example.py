"""Build a stripe texture with independently known directional pair counts."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "cooccurrence_angles.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    stripes = np.tile(np.array([0, 255], dtype=np.uint8), (96, 50))
    ok, png = cv2.imencode(".png", stripes)
    if not ok:
        raise ValueError("Could not encode the stripe fixture")
    (assets / "stripes.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "stripes",
            "Alternating vertical stripes",
            [0, 0],
            path="assets/stripes.png",
            path_base="project",
            color_format="gray",
        )
        add("region.shape", "roi", "48 × 48 texture sample", [320, 235], rectangle=[24, 24, 48, 48])
        graph.connect("stripes", "image", "roi", "image")
        for key, title, top, mode in (
            ("full", "Full frame probabilities", -30, "probability"),
            ("selected", "Selected patch counts", 235, "counts"),
        ):
            add(
                "inspect.gray_level_cooccurrence",
                key,
                title,
                [650, top],
                sampling="distance_angle",
                distances=[1, 2],
                angles_degrees=[0, 90],
                levels=8,
                symmetric=True,
                matrix_mode=mode,
            )
            graph.connect("stripes", "image", key, "image")
        graph.connect("roi", "region", "selected", "region")
        comment = add(
            "layout.comment", "credit", "Measure how texture changes with direction", [0, -275]
        )
        comment.node_size = "large"
        comment.description = (
            "Original synthetic fixture by OpenCVDataflowGUI contributors (MIT). "
            "The 100 × 96 image alternates black and white every column."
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
