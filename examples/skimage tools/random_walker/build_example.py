"""Build a seeded noisy ellipse with an independent ground-truth mask."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    assets = output / "assets"
    project = output / "random_walker.json"
    if assets.exists() or project.exists():
        raise FileExistsError("Choose an empty destination. Existing fixtures are preserved.")
    assets.mkdir(parents=True)
    y, x = np.indices((64, 80))
    truth = ((x - 40) / 17) ** 2 + ((y - 32) / 15) ** 2 <= 1
    noisy = 0.28 + 0.20 * truth + np.random.default_rng(829).normal(0, 0.046, truth.shape)
    pixels = np.rint(np.clip(noisy, 0, 1) * 65535).astype(np.uint16)
    for name, image in (("noisy", pixels), ("truth", truth.astype(np.uint8) * 255)):
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.position, block.name = position, name
        return block

    try:
        add(
            "input.file",
            "source",
            "Noisy 16-bit ellipse",
            [0, 0],
            path="assets/noisy.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        add(
            "inspect.watershed_point_seeds",
            "seeds",
            "Edit class markers",
            [330, -20],
            foreground_points=[[40, 32]],
            background_points=[[10, 10], [70, 10], [10, 52], [70, 52], [40, 10], [40, 55]],
            background_mode="points",
            radius=4,
        )
        add(
            "skimage.random_walker",
            "walk",
            "Segment from markers",
            [660, 85],
            beta=180.0,
            mode="bf",
            probabilities=True,
        )
        add("flow.select_entry", "probability", "Foreground probability", [980, 85], index=1)
        comment = add("layout.comment", "credit", "Random walker on a noisy target", [0, -265])
        comment.node_size = "large"
        comment.description = (
            "Original image and reference mask by OpenCVDataflowGUI contributors (MIT). "
            "Edit the foreground and background markers on the seed block. "
            "Review the segmentation and foreground probability after running."
        )
        graph.connect("source", "image", "seeds", "image")
        graph.connect("source", "image", "walk", "image")
        graph.connect("seeds", "markers", "walk", "markers")
        graph.connect("walk", "probabilities", "probability", "group")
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
