"""Generate an annotated cluttered fixture and compare BING proposal orderings."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

PARTS = [[33, 31, 54, 48], [141, 114, 63, 75], [295, 28, 57, 55]]


def scene():
    rng = np.random.default_rng(619)
    height, width = 230, 352
    noise = rng.integers(32, 93, (height, width), np.uint8)
    image = cv2.cvtColor(cv2.GaussianBlur(noise, (5, 5), 1), cv2.COLOR_GRAY2BGR)
    for _ in range(32):
        x, y = rng.integers(4, width - 4), rng.integers(4, height - 4)
        cv2.circle(image, (x, y), int(rng.integers(1, 5)), (92, 76, 86), -1)
    colors = [(200, 202, 221), (190, 228, 242), (246, 192, 128)]
    for (x, y, w, h), color in zip(PARTS, colors, strict=True):
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, -1)
        cv2.circle(image, (x + w // 2, y + h // 2), int(min(w, h) * 0.18), (42, 48, 34), -1)
        for row in (y + 8, y + h - 9):
            cv2.line(image, (x + 8, row), (x + w - 9, row), (140, 142, 163), 2)
    return image


def build(output):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", scene(), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise OSError("Could not encode the cluttered scene")
    (assets / "clutter.png").write_bytes(data.tobytes())
    (assets / "truth.json").write_text(
        json.dumps({"xywh": PARTS}, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, list(position)
        return block

    try:
        note = add("layout.comment", "note", "Compare BING proposal ranking", (20, -260))
        note.node_size = "large"
        note.description = (
            "Run Once. Compare model order and native score sorting on three synthetic parts. "
            "Both use the model from OpenCV Contrib 5.0.0. Source and license are in the README."
        )
        source = add(
            "input.file",
            "source",
            "Three parts on textured background",
            (20, 120),
            path="assets/clutter.png",
            path_base="project",
            color_format="bgr",
        )
        source.exposed_outputs = ("image",)
        for key, title, y in (
            ("model_order", "Model order", 20),
            ("native_score", "Native score", 280),
        ):
            block = add("inspect.bing_objectness", key, title, (320, y), ordering=key)
            block.exposed_outputs = ("image", "collection", "proposals", "count")
            graph.connect("source", "image", key, "image")
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise RuntimeError(checked["issues"])
        graph.save(output / "bing_objectness.json")
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
