"""Build a 16-bit color chart and its histogram correction graph."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "histogram_matching.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    y, x = np.mgrid[:96, :128]
    levels = 3 * x + 2 * y
    levels[18:60, 24:54] += 125
    levels[(x - 94) ** 2 + (y - 55) ** 2 < 15**2] += 185
    images = {
        "source": np.stack((2000 + 22 * levels, 6000 + 12 * levels, 2900 + 35 * levels), axis=-1),
        "reference": np.stack(
            (10000 + 7 * levels, 8000 + 41 * levels, 22000 + 13 * levels), axis=-1
        ),
    }
    for key, image in images.items():
        ok, encoded = cv2.imencode(".png", image.astype(np.uint16))
        if not ok:
            raise ValueError(f"Could not encode {key} color chart")
        (assets / f"{key}.png").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        for key, title, y in (
            ("source", "Load color drift sample", 250),
            ("reference", "Load reference chart", 0),
        ):
            add(
                "input.file",
                key,
                title,
                [0, y],
                path=f"assets/{key}.png",
                path_base="project",
                pixel_depth="unchanged",
                color_format="bgr",
            )
        match = add(
            "skimage.match_histograms", "match", "Match the reference histograms", [345, 250]
        )
        match.exposed_inputs = ["image", "reference"]
        quality = add(
            "inspect.image_quality",
            "quality",
            "Check matched image RMSE",
            [695, 0],
            metric="rmse",
            check_threshold=True,
            threshold=0.0,
        )
        quality.exposed_inputs = ["image_a", "image_b"]
        graph.connect("source", "image", match.id, "image")
        graph.connect("reference", "image", match.id, "reference")
        graph.connect("reference", "image", quality.id, "image_a")
        graph.connect(match.id, "image", quality.id, "image_b")
        note = add("layout.comment", "credit", "Correct channel drift", [0, -245])
        note.node_size = "large"
        note.description = (
            "Original synthetic 16-bit charts by OpenCVDataflowGUI contributors (MIT). "
            "The reference and sample use distinct monotonic intensity responses. "
            "Independent channel matching reconstructs the reference values exactly."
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
