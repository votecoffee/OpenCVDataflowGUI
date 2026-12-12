"""Build a 16-bit unevenly lit plate with two known marks and clean controls."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

HEIGHT, WIDTH = 188, 320
TRUTH = {
    "marks": [[44, 87, 7, 23], [247, 87, 7, 23]],
    "adjacent_background": [[59, 87, 7, 23], [262, 87, 7, 23]],
    "clean_windows": [[88, 76, 30, 42], [209, 76, 30, 42]],
}


def plate():
    x = np.indices((HEIGHT, WIDTH))[1]
    levels = 0.075 + (0.92 - 0.075) / (1 + np.exp(-(x - 160) / 11))
    for x, y, width, height in TRUTH["marks"]:
        levels[y : y + height, x : x + width] *= 0.66
    return np.rint(levels * 65535).astype(np.uint16)


def build(output):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", plate(), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise OSError("Could not encode the 16-bit plate")
    (assets / "plate.png").write_bytes(encoded.tobytes())
    (assets / "truth.json").write_text(
        json.dumps(TRUTH, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, list(position)
        return block

    try:
        note = add("layout.comment", "note", "Compare two display conversions", (20, -240))
        note.node_size = "large"
        note.description = (
            "Run Once. Compare the two known marks under mixed illumination. "
            "Both branches output 8-bit images. See the README for measured contrast "
            "and the clean-window controls. Original synthetic image."
        )
        source = add(
            "input.file",
            "source",
            "16-bit plate",
            (20, 120),
            path="assets/plate.png",
            path_base="project",
            color_format="unchanged",
            pixel_depth="unchanged",
        )
        source.exposed_outputs = ("image",)
        add(
            "cv.convert",
            "linear",
            "Linear byte conversion",
            (315, 20),
            color_format="unchanged",
            pixel_depth="uint8",
        )
        add("cv.tonemap_retina", "retina", "Retina local adaptation", (315, 280))
        for target in ("linear", "retina"):
            graph.connect("source", "image", target, "image")
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise RuntimeError(checked["issues"])
        graph.save(output / "retina_tonemap.json")
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
