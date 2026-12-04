"""Build a panel of known bright disks and compare three scale-space detectors."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "scale_space_blobs.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    panel = np.full((145, 195), 8000, dtype=np.uint16)
    for x, y, radius in ((35, 48, 7), (93, 94, 12), (148, 52, 20)):
        cv2.circle(panel, (x, y), radius, 48000, -1)
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the disk panel")
    (assets / "disks.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "panel",
            "Three 16-bit reference disks",
            [0, 0],
            path="assets/disks.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        for key, title, top, options in (
            (
                "log",
                "Laplacian of Gaussian",
                -260,
                {"min_sigma": 3, "max_sigma": 17, "num_sigma": 15, "threshold": 0.21},
            ),
            (
                "dog",
                "Difference of Gaussians",
                10,
                {"min_sigma": 3, "max_sigma": 17, "sigma_ratio": 1.18, "threshold": 0.20},
            ),
            (
                "doh",
                "Determinant of Hessian",
                280,
                {"min_sigma": 4, "max_sigma": 26, "num_sigma": 23, "threshold": 0.008},
            ),
        ):
            add(f"skimage.blob_{key}", key, title, [365, top], minimum_count=3, **options)
            graph.connect("panel", "image", key, "image")
        comment = add(
            "layout.comment", "credit", "Compare scale and position on known disks", [0, -365]
        )
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit fixture by OpenCVDataflowGUI contributors (MIT). "
            "Reference disk radii are 7, 12, and 20 pixels."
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
