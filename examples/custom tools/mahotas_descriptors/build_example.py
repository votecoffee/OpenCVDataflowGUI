"""Generate a synthetic silhouette and texture chart and its inspection graph."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project = output / "mahotas_descriptors.json"
    assets = output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a new destination for the chart")
    assets.mkdir(parents=True)

    chart = np.zeros((208, 256), np.uint8)
    shape = np.zeros((96, 96), np.uint8)
    polygon = np.array([[20, 20], [69, 20], [69, 37], [38, 37], [38, 72], [20, 72]])
    cv2.fillPoly(shape, [polygon], 220)
    chart[8:104, 16:112] = shape
    chart[8:104, 144:240] = np.rot90(shape)
    rows, columns = np.indices((80, 96))
    stripes = (columns // 4) % 2
    checks = (columns // 4 + rows // 4) % 2
    chart[120:200, 16:112] = 48 + 144 * stripes
    chart[120:200, 144:240] = 48 + 144 * checks
    if not cv2.imwrite(str(assets / "shape_texture_chart.png"), chart):
        raise OSError("Could not save the feature chart")

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        source = add(
            "input.file", "source", "Load feature chart", [0, 245],
            path="assets/shape_texture_chart.png", path_base="project", color_format="gray",
        )
        windows = (
            ("shape", "Silhouette", [16, 8, 96, 96], "mahotas.zernike_moments"),
            ("turned", "Quarter-turn silhouette", [144, 8, 96, 96], "mahotas.zernike_moments"),
            ("stripes", "Stripes", [16, 120, 96, 80], "mahotas.pftas"),
            ("checks", "Checkerboard", [144, 120, 96, 80], "mahotas.pftas"),
        )
        for index, (key, name, rectangle, block_type) in enumerate(windows):
            y = 200 * index
            region = add("region.shape", f"{key}_window", f"{name} window", [310, y],
                         rectangle=rectangle)
            region.exposed_outputs = ["region"]
            tool = add(block_type, key, name, [640, y])
            tool.exposed_inputs = ["image", "region"]
            graph.connect(source.id, "image", region.id, "image")
            graph.connect(source.id, "image", tool.id, "image")
            graph.connect(region.id, "region", tool.id, "region")

        note = add("layout.comment", "guide", "Compare shape and texture", [0, -185])
        note.node_size = "large"
        note.description = (
            "Original synthetic chart by OpenCVDataflowGUI contributors (MIT). Compare both "
            "silhouette vectors after a quarter turn. The stripe and checkerboard windows "
            "have the same intensities and pixel counts but different texture descriptors."
        )
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise ValueError(checked["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
