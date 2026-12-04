"""Build aligned sparse labels and compare palette and mean-color rendering."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "label_coloring.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    labels = np.zeros((96, 160), np.uint16)
    cv2.circle(labels, (32, 49), 18, 7, -1)
    cv2.rectangle(labels, (62, 29), (100, 68), 300, -1)
    cv2.ellipse(labels, (130, 46), (17, 23), 22, 0, 360, 62000, -1)
    y, x = np.indices(labels.shape)
    underlay = (32 + (x + y) // 12).astype(np.uint8)
    for label, center in ((7, 96), (300, 130), (62000, 165)):
        shade = center + ((x + 2 * y) % 48)
        selected = labels == label
        underlay[selected] = shade[selected]

    for name, image in (("labels", labels), ("underlay", underlay)):
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        for key, title, position in (
            ("labels", "Load sparse label IDs", [0, 0]),
            ("underlay", "Load the grayscale underlay", [0, 255]),
        ):
            add(
                "input.file",
                key,
                title,
                position,
                path=f"assets/{key}.png",
                path_base="project",
                pixel_depth="unchanged",
                color_format="gray",
            )
        overlay = add(
            "skimage.label2rgb",
            "overlay",
            "Overlay the label palette",
            [350, 0],
            palette="high_contrast",
            alignment="pixel_grid",
        )
        average = add(
            "skimage.label2rgb",
            "average",
            "Fill with mean intensity",
            [350, 255],
            mode="avg",
            alignment="pixel_grid",
        )
        measure = add(
            "inspect.measure_label_regions",
            "measure",
            "Measure the original labels",
            [700, 0],
        )
        measure.exposed_inputs = ["labels"]
        for rendering in (overlay, average):
            graph.connect("labels", "image", rendering.id, "labels")
            graph.connect("underlay", "image", rendering.id, "image")
        graph.connect(overlay.id, "labels", measure.id, "labels")
        note = add("layout.comment", "credit", "Two ways to render a label plane", [0, -255])
        note.node_size = "large"
        note.description = (
            "Original synthetic images by OpenCVDataflowGUI contributors (MIT). "
            "Overlay a palette or fill each of the three labels with the mean underlay intensity. "
            "The palette branch also passes the source IDs to the measurement block."
        )
        validated = validate_graph(graph)
        if not validated["valid"]:
            raise ValueError(validated["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
