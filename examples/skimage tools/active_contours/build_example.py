"""Generate the 16-bit active contour comparison and its independent reference mask."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(project):
    assets = project.parent / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    y, x = np.indices((96, 112))
    truth = ((x - 56) / 28) ** 2 + ((y - 48) / 23) ** 2 <= 1
    intensity = 0.22 + 0.52 * gaussian_filter(truth.astype(float), 1.7)
    intensity += np.random.default_rng(325).normal(0, 0.012, truth.shape)
    samples = np.rint(np.clip(intensity, 0, 1) * 65535).astype(np.uint16)
    for name, image in (("target", samples), ("truth", truth.astype(np.uint8) * 255)):
        valid, png = cv2.imencode(".png", image)
        if not valid:
            raise ValueError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    registry, graph = builtin_registry(), Graph()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "image",
            "16-bit blurred target",
            [0, 0],
            path="assets/target.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        add(
            "region.shape",
            "seed",
            "Edit starting circle",
            [320, 0],
            shape="circle",
            center=[56, 48],
            radius=28,
        )
        add("skimage.active_contour", "snake", "Follow edges", [640, -125], gamma=0.1, samples=96)
        vese = add(
            "skimage.chan_vese",
            "vese",
            "Fit inside and outside",
            [640, 155],
            mu=0.2,
            dt=3.0,
            diagnostics=True,
        )
        vese.exposed_outputs += ["level_set", "energy"]
        comment = add("layout.comment", "credit", "Compare active contours", [0, -285])
        comment.node_size = "large"
        comment.description = (
            "Original 16-bit target and reference mask by OpenCVDataflowGUI contributors (MIT). "
            "Edit the starting circle, then compare the two refined boundaries."
        )
        graph.connect("image", "image", "seed", "image")
        for tool in ("snake", "vese"):
            graph.connect("image", "image", tool, "image")
            graph.connect("seed", "region", tool, "region")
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
