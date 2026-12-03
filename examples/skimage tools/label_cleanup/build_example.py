"""Build sparse labels with border-touching and measurable interior components."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def fixture():
    y, x = np.indices((72, 96))
    labels = np.zeros(x.shape, dtype=np.uint16)
    labels[10:26, 0:8] = 10
    labels[12:24, 30:46] = 900
    radius_squared = (x - 69) ** 2 + (y - 40) ** 2
    labels[(radius_squared <= 81) & (radius_squared >= 25)] = 60000
    labels[47:55, 94:96] = 60000
    return labels


def build(output):
    assets = output / "assets"
    project = output / "label_cleanup.json"
    if assets.exists() or project.exists():
        raise FileExistsError("Choose an empty destination. Existing fixtures are preserved.")
    assets.mkdir(parents=True)
    ok, png = cv2.imencode(".png", fixture())
    if not ok:
        raise ValueError("Could not encode original label fixture")
    (assets / "sparse_labels.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.position, block.name = position, name
        return block

    try:
        add(
            "input.file",
            "source",
            "Sparse 16-bit labels",
            [0, 0],
            path="assets/sparse_labels.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        add("skimage.relabel_sequential", "compact", "Compact label IDs", [295, 0])
        add("skimage.clear_border", "clear", "Clear border components", [590, 0], buffer_size=1)
        add("inspect.measure_label_regions", "measure", "Measure retained labels", [885, 0])
        comment = add("layout.comment", "credit", "Clean up a sparse segmentation", [0, -250])
        comment.node_size = "large"
        comment.description = (
            "Original label fixture by OpenCVDataflowGUI contributors (MIT). "
            "Compact IDs 10, 900, and 60000, then clear edge components. "
            "The ring survives even though a disconnected component shares its label."
        )
        graph.connect("source", "image", "compact", "labels")
        graph.connect("compact", "labels", "clear", "labels")
        graph.connect("clear", "labels", "measure", "labels")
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
