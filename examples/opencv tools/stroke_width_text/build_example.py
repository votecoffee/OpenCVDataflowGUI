"""Create a labeled text plate and a control made of isolated strokes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

CASES = (
    ("dark_text", "CODE 314", "dark on light", (40, 35, 380, 112), 5),
    ("bright_text", "PORT", "light on dark", (60, 185, 380, 112), 7),
    ("non_text", "", "both", (50, 340, 380, 112), 0),
)


def fixtures():
    chart = np.full((486, 490), 95, np.uint8)
    truth = {}
    for key, label, polarity, (x, y, width, height), thickness in CASES:
        stroke = np.zeros((height, width), np.uint8)
        if label:
            cv2.putText(
                stroke,
                label,
                (16, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.35,
                255,
                thickness,
                cv2.LINE_AA,
            )
            fg, bg = (25, 230) if polarity == "dark on light" else (230, 25)
            lx, ly, w, h = cv2.boundingRect(stroke)
            bounds = [x + lx, y + ly, w, h]
        else:
            fg, bg = 235, 32
            cv2.line(stroke, (18, 27), (124, 27), 255, 6, cv2.LINE_AA)
            cv2.line(stroke, (166, 92), (224, 17), 255, 8, cv2.LINE_AA)
            cv2.line(stroke, (273, 73), (354, 92), 255, 11, cv2.LINE_AA)
            bounds = None
        plate = np.rint(bg + stroke.astype(np.float64) * ((fg - bg) / 255)).astype(np.uint8)
        chart[y : y + height, x : x + width] = plate
        truth[key] = {
            "text": label,
            "glyph_bounds": bounds,
            "working_rectangle": [x, y, width, height],
            "polarity": polarity,
            "drawing_thickness_px": thickness or None,
        }
    return chart, truth


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    image, truth = fixtures()
    ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise OSError("Could not encode the text plate")
    (output / "plate.png").write_bytes(png.tobytes())
    (output / "truth.json").write_text(
        json.dumps(truth, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    registry = builtin_registry()
    for key, label, polarity, rectangle, _ in CASES:
        graph = Graph()

        def add(kind, block_id, title, pos, **parameters):
            block = graph.add(registry.create(kind, block_id=block_id, parameters=parameters))
            block.name, block.position = title, list(pos)
            return block

        try:
            note = add("layout.comment", "note", "Verify printed text by stroke width", (20, -230))
            note.node_size = "large"
            note.description = (
                f"Run Once. Inspect the original plate and boxes around {label}. "
                "The region limits native processing. Original synthetic fixture."
                if label
                else "Run Once. The isolated strokes should fail the text-presence check. "
                "Original synthetic fixture."
            )
            source = add(
                "input.file",
                "source",
                "Text and stroke plate",
                (20, 100),
                path="plate.png",
                path_base="project",
                color_format="gray",
            )
            source.exposed_outputs = ("image",)
            region = add(
                "region.shape",
                "roi",
                "Inspect one plate",
                (270, 20),
                shape="rectangle",
                rectangle=list(rectangle),
            )
            region.exposed_outputs = ("region",)
            detect = add(
                "cv.text_swt",
                "detect",
                "Find text groups",
                (530, 125),
                polarity=polarity,
                minimum_count=1,
            )
            detect.exposed_inputs = ("image", "region")
            detect.exposed_outputs = ("image", "regions", "components", "count")
            finish = add("inspect.final_judgment", "finish", "Judge text presence", (815, 235))
            finish.exposed_inputs = ("value",)
            graph.connect(source.id, "image", region.id, "image")
            graph.connect(source.id, "image", detect.id, "image")
            graph.connect(region.id, "region", detect.id, "region")
            graph.connect(detect.id, "count", finish.id, "value")
            checked = validate_graph(graph)
            if not checked["valid"]:
                raise RuntimeError(checked["issues"])
            graph.save(output / f"{key}.json")
        finally:
            graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
