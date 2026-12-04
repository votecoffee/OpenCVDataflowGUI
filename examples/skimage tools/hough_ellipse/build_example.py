"""Build a rotated ellipse edge fixture and fit an editable inspection region."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "hough_ellipse.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    edges = np.zeros((101, 137), np.uint8)
    cv2.ellipse(edges, (70, 46), (31, 18), 28, 0, 360, 255, 1)
    cv2.circle(edges, (20, 77), 11, 255, 1)
    cv2.line(edges, (116, 17), (121, 87), 255, 1)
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
            "Exclude distractor edges",
            [285, 245],
            rectangle=[35, 13, 75, 69],
        )
        detect = add(
            "skimage.hough_ellipse",
            "detect",
            "Find the rotated ellipse",
            [560, 245],
            minimum_votes=10,
            accuracy=2.0,
            minimum_size=10,
            maximum_minor_radius=26,
            maximum_results=5,
        )
        detect.exposed_inputs = ["image", "region"]
        detect.exposed_outputs = ["image", "collection", "best_fit", "report"]
        region = add(
            "region.fitted_shape",
            "inspection_region",
            "Use the highest-vote ellipse",
            [875, 0],
        )
        graph.connect(source.id, "image", roi.id, "image")
        graph.connect(source.id, "image", detect.id, "image")
        graph.connect(roi.id, "region", detect.id, "region")
        graph.connect(detect.id, "best_fit", region.id, "fit")
        graph.connect(detect.id, "image", region.id, "image")
        comment = add("layout.comment", "credit", "Find a rotated ellipse", [0, -260])
        comment.node_size = "large"
        comment.description = (
            "Original fixture by OpenCVDataflowGUI contributors (MIT). "
            "The target is centered at X 70, Y 46 with full axes of 62 and 36 pixels "
            "and a 28-degree clockwise angle. The box excludes the other edges."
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
