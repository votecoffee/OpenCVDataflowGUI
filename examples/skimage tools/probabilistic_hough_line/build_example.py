"""Create a broken-edge fixture and compare two native line gap limits."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "probabilistic_hough_line.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    edges = np.zeros((86, 142), np.uint8)
    edges[39, 18:52] = 255
    edges[39, 58:113] = 255
    edges[70, 22:125] = 255
    ok, encoded = cv2.imencode(".png", edges)
    if not ok:
        raise ValueError("Could not encode the broken-edge fixture")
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
            "Load broken horizontal edge",
            [0, 0],
            path="assets/edges.png",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        roi = add(
            "region.shape",
            "roi",
            "Keep the edge under inspection",
            [280, 225],
            rectangle=[13, 28, 111, 24],
        )
        graph.connect(source.id, "image", roi.id, "image")
        for key, gap, top in (("separate", 5, 0), ("joined", 6, 280)):
            line = add(
                "skimage.probabilistic_hough_line",
                key,
                f"Allow {gap} missing pixels",
                [610, top],
                threshold=5,
                line_length=20,
                line_gap=gap,
                angle_bins=1,
                theta_start_degrees=-90.0,
                seed=0,
            )
            line.exposed_inputs = ["image", "region"]
            line.exposed_outputs = ["collection", "segments", "count"]
            graph.connect(source.id, "image", line.id, "image")
            graph.connect(roi.id, "region", line.id, "region")
        comment = add("layout.comment", "credit", "Check an edge break", [0, -255])
        comment.node_size = "large"
        comment.description = (
            "Original fixture by OpenCVDataflowGUI contributors (MIT). "
            "Six missing pixels separate the two parts of the upper edge. "
            "Both blocks search the same row orientation and use the same seed."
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
