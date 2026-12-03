"""Build an anisotropic seed-expansion fixture and a two-band segmentation."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def fixture():
    seeds = np.zeros((60, 84), np.uint16)
    seeds[29, 30], seeds[29, 42] = 7, 62000
    bands = np.zeros_like(seeds)
    bands[23:30, 20:53] = 501
    bands[30:37, 20:53] = 55000
    return {"seeds": seeds, "bands": bands}


def build(output):
    assets = output / "assets"
    project = output / "label_expansion_join.json"
    if assets.exists() or project.exists():
        raise FileExistsError("Choose an empty destination. Existing fixtures are preserved.")
    assets.mkdir(parents=True)
    for name, image in fixture().items():
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode label fixture {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.position, block.name = position, name
        return block

    try:
        for key, name, position in (
            ("seeds", "Sparse seed IDs", [0, 0]),
            ("bands", "Two-band segmentation", [300, 240]),
        ):
            add(
                "input.file",
                key,
                name,
                position,
                path=f"assets/{key}.png",
                path_base="project",
                pixel_depth="unchanged",
                color_format="gray",
            )
        add(
            "skimage.expand_labels",
            "grow",
            "Grow seeds by 6 units",
            [300, 0],
            distance=6.0,
            spacing_y=2.0,
            spacing_x=1.0,
        )
        add(
            "skimage.join_segmentations",
            "join",
            "Join expanded seeds with bands",
            [600, 0],
            alignment="pixel_grid",
        )
        add("inspect.measure_label_regions", "measure", "Measure joined regions", [900, 0])
        comment = add("layout.comment", "credit", "Grow seeds and refine label regions", [0, -245])
        comment.node_size = "large"
        comment.description = (
            "Original label planes by OpenCVDataflowGUI contributors (MIT). "
            "Row spacing is twice column spacing. Each grown seed crosses two bands. "
            "The join maps its six foreground IDs back to the original sparse IDs."
        )
        graph.connect("seeds", "image", "grow", "labels")
        graph.connect("grow", "labels", "join", "labels_a")
        graph.connect("bands", "image", "join", "labels_b")
        graph.connect("join", "labels", "measure", "labels")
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
