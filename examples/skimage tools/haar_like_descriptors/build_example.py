"""Build a 16-bit panel that reuses the same Haar layout on two patches."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "haar_like_descriptors.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    panel = np.full((56, 96), 6500, dtype=np.uint16)
    x = np.arange(24)
    panel[20:36, 12:36] = 9000 + 300 * x
    panel[20:36, 62:86] = 16000 + 600 * x
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the Haar fixture")
    (assets / "ramps.png").write_bytes(png.tobytes())

    registry, graph = builtin_registry(), Graph()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "panel",
            "Two 16-bit ramps",
            [0, 0],
            path="assets/ramps.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        for key, left, top, name in (
            ("reference", 12, -118, "Build the feature layout"),
            ("inspection", 62, 186, "Reuse the layout"),
        ):
            region = key + "_region"
            add("region.shape", region, "24 × 16 patch", [320, top], rectangle=[left, 20, 24, 16])
            add(
                "skimage.haar_like_feature",
                key,
                name,
                [670, top],
                family="type-2-x",
                features_per_family=8,
                feature_index=3,
            )
            graph.connect("panel", "image", region, "image")
            graph.connect("panel", "image", key, "image")
            graph.connect(region, "region", key, "region")
        graph.connect("reference", "layout", "inspection", "layout")
        comment = add("layout.comment", "credit", "Compare identical Haar rectangles", [0, -280])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit panel by OpenCVDataflowGUI contributors (MIT). "
            "The right ramp has twice the horizontal slope of the left ramp."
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
