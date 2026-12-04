"""Build a three-line voting fixture with a length filter and a position sort."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "hough_line.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    edges = np.zeros((96, 144), np.uint8)
    for start, end in (
        ((18, 28), (108, 28)),
        ((46, 10), (46, 80)),
        ((15, 55), (38, 78)),
        ((130, 10), (130, 85)),
    ):
        cv2.line(edges, start, end, 255, 1)
    ok, encoded = cv2.imencode(".png", edges)
    if not ok:
        raise ValueError("Could not encode edge fixture")
    (assets / "edges.png").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.file",
            "edges",
            "Load single-pixel edges",
            [0, 0],
            path="assets/edges.png",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        roi = add(
            "region.shape",
            "roi",
            "Exclude right-hand distractor",
            [260, 235],
            rectangle=[10, 6, 105, 80],
        )
        peaks = add(
            "skimage.hough_line",
            "peaks",
            "Find angle-distance peaks",
            [560, 0],
            minimum_votes=22,
            min_distance=5,
            min_angle=6,
            maximum_lines=12,
        )
        peaks.exposed_inputs = ["image", "region"]
        peaks.exposed_outputs = ["accumulator", "axes", "polar_lines", "collection"]
        filtered = add(
            "collection.filter",
            "long_lines",
            "Keep spans ≥ 60 px",
            [865, 0],
            metric="length",
            minimum=60.0,
        )
        filtered.exposed_inputs = ["collection"]
        ordered = add(
            "collection.sort",
            "ordered",
            "Sort left to right",
            [1165, 0],
            metric="center_x",
            direction="ascending",
        )
        graph.connect(source.id, "image", roi.id, "image")
        graph.connect(source.id, "image", peaks.id, "image")
        graph.connect(roi.id, "region", peaks.id, "region")
        graph.connect(peaks.id, "collection", filtered.id, "collection")
        graph.connect(filtered.id, "collection", ordered.id, "collection")
        comment = add("layout.comment", "credit", "Measure straight edges", [0, -255])
        comment.node_size = "large"
        comment.description = (
            "Original edge fixture by OpenCVDataflowGUI contributors (MIT). "
            "The search region excludes the far-right edge. The length filter rejects "
            "the short diagonal. The final collection orders the two remaining lines by X."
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
