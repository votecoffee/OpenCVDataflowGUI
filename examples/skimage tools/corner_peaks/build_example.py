"""Build a reference panel and connect two corner maps to peak selection."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "corner_peaks.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    panel = np.full((108, 164), 25000, dtype=np.uint16)
    cv2.rectangle(panel, (18, 33), (64, 79), 46000, -1)
    cv2.rectangle(panel, (94, 20), (145, 72), 5000, -1)
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the corner fixture")
    (assets / "panel.png").write_bytes(png.tobytes())
    registry, graph = builtin_registry(), Graph()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "panel",
            "Bright and dark rectangles",
            [0, 0],
            path="assets/panel.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        add(
            "skimage.corner_foerstner",
            "foerstner",
            "Förstner weight and roundness",
            [330, -155],
            sigma=1.35,
            minimum_roundness=0.35,
        )
        add(
            "skimage.corner_kitchen_rosenfeld",
            "kitchen",
            "Signed corner response",
            [330, 160],
            border="reflect",
        )
        for node, output_port, title, top in (
            ("foerstner", "weight", "Weight peaks within round candidates", -155),
            ("kitchen", "response", "Positive response peaks", 160),
        ):
            peak = node + "_peaks"
            add(
                "skimage.peak_local_max",
                peak,
                title,
                [700, top],
                min_distance=6,
                use_relative_threshold=True,
                threshold_rel=0.2,
            )
            graph.connect("panel", "image", node, "image")
            graph.connect(node, output_port, peak, "image")
        graph.connect("foerstner", "candidates", "foerstner_peaks", "mask")
        comment = add(
            "layout.comment", "credit", "Compare corner response and peak selection", [0, -295]
        )
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit panel by OpenCVDataflowGUI contributors (MIT). "
            "The two rectangles have independently known corner coordinates and opposite contrast."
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
