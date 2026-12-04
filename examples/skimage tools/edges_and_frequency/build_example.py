"""Build 16-bit orientation and spatial-frequency test fixtures."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "edges_and_frequency.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    edges = np.full((112, 192), 9000, dtype=np.uint16)
    shapes = [
        np.array([[20, 33], [72, 33], [72, 79], [20, 79]], dtype=np.int32),
        np.array([[132, 19], [166, 53], [132, 87], [98, 53]], dtype=np.int32),
    ]
    cv2.fillPoly(edges, shapes, 30000)
    x = np.arange(192, dtype=np.float64)
    samples = 20000 + 2400 * sum(np.cos(2 * np.pi * count * x / x.size) for count in (4, 18, 62))
    wave = np.tile(np.rint(samples).astype(np.uint16), (96, 1))
    for name, image in (("edges", edges), ("frequencies", wave)):
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        for name, title, top in (
            ("edges", "Rectangles at two angles", -110),
            ("frequencies", "Three spatial frequencies", 215),
        ):
            add(
                "input.file",
                name,
                title,
                [0, top],
                path=f"assets/{name}.png",
                path_base="project",
                color_format="gray",
                pixel_depth="unchanged",
            )
        add("skimage.farid", "farid", "Farid gradient magnitude", [384, -110])
        add(
            "skimage.butterworth",
            "band_pass",
            "Keep the middle frequency",
            [384, 120],
            mode="band_pass",
            cutoff=0.06,
            upper_cutoff=0.18,
            order=4.0,
        )
        add(
            "skimage.window",
            "window",
            "Hamming taper across columns",
            [384, 395],
            window="hamming",
            axes="x",
        )
        graph.connect("edges", "image", "farid", "image")
        graph.connect("frequencies", "image", "band_pass", "image")
        graph.connect("frequencies", "image", "window", "image")
        comment = add(
            "layout.comment", "credit", "Edge orientation and spatial frequency", [0, -376]
        )
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit images by OpenCVDataflowGUI contributors (MIT). "
            "The frequency fixture has equal-amplitude tones of 4, 18, and 62 cycles per row."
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
