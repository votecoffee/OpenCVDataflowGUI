"""Build a paired color swatch chart and an aligned Delta E inspection."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "delta_e_inspection.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    height, width = 96, 144
    reference = np.full((height, width, 3), 42, dtype=np.uint8)
    reference[18:54, 14:54] = (56, 114, 162)
    reference[18:54, 82:130] = (140, 108, 69)
    reference[64:82, 14:130] = (145, 145, 145)
    sample = reference.copy()
    sample[18:54, 14:54] = (60, 117, 164)
    sample[24:48, 94:118] = (104, 139, 52)
    ok, chart = cv2.imencode(".png", np.concatenate((reference, sample), axis=1))
    if not ok:
        raise ValueError("Could not encode the synthetic chart")
    (assets / "paired_swatches.png").write_bytes(chart.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.file",
            "chart",
            "Load paired swatch chart",
            [0, 0],
            path="assets/paired_swatches.png",
            path_base="project",
            pixel_depth="uint8",
            color_format="bgr",
        )
        reference_crop = add(
            "cv.crop", "reference", "Reference swatches", [340, 0], width=width, height=height
        )
        sample_crop = add(
            "cv.crop", "sample", "Sample swatches", [340, 250], x=width, width=width, height=height
        )
        compare = add(
            "skimage.delta_e",
            "compare",
            "Inspect color agreement",
            [710, 125],
            metric="ciede2000",
            alignment="pixel_grid",
            check_threshold=True,
            maximum_failed_fraction=0.05,
        )
        compare.exposed_inputs = ["image", "reference"]
        graph.connect(source.id, "image", reference_crop.id, "image")
        graph.connect(source.id, "image", sample_crop.id, "image")
        graph.connect(reference_crop.id, "image", compare.id, "reference")
        graph.connect(sample_crop.id, "image", compare.id, "image")
        note = add("layout.comment", "credit", "Paired color swatches", [0, -265])
        note.node_size = "large"
        note.description = (
            "Original synthetic chart by OpenCVDataflowGUI contributors (MIT). "
            "Compare aligned reference and sample crops using a Delta E tolerance of 2. "
            "The larger shift covers 576 pixels and the smaller shift remains within tolerance."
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
