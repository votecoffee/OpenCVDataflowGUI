"""Build original word crops for the native HMM recognizer."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.text_hmm import transition_digest, transition_table

MODEL = "OCRHMM_knn_model_data.xml.gz"
SHA256 = "bb23f7b84917963ae7e5133edf4ae2f6d9b3d1aa50a94c622ed6885bf058c290"
LEXICON = ["PORT", "LOT5", "CODE", "BOLT", "FILL", "INLET"]
SMOOTHING = 0.4
WORD_CASES = (
    ("ambiguous_port", "PORT", "dark on light", (24, 22, 310, 78)),
    ("bright_lot", "LOT5", "light on dark", (46, 123, 310, 78)),
    ("outside_lexicon", "ZEBRA", "dark on light", (30, 224, 310, 78)),
)


def make_plate():
    plate = np.full((326, 384), 117, np.uint8)
    truth = {}
    for filename, text, polarity, crop in WORD_CASES:
        x, y, w, h = crop
        stencil = np.zeros((h, w), np.uint8)
        cv2.putText(stencil, text, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 4, cv2.LINE_AA)
        fg, bg = (25, 230) if polarity == "dark on light" else (230, 25)
        pixels = np.rint(bg + stencil.astype(np.float64) * ((fg - bg) / 255)).astype(np.uint8)
        plate[y : y + h, x : x + w] = pixels
        binary = cv2.threshold(stencil, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        left, top, cols, rows = cv2.boundingRect(binary)
        truth[filename] = {
            "printed_text": text,
            "crop": list(crop),
            "foreground_bounds": [x + left, y + top, cols, rows],
        }
    return plate, truth


def build_graph(output, registry, filename, text, polarity, crop, lexicon, strict):
    graph = Graph()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, list(position)
        return block

    try:
        note = add("layout.comment", "note", "Read one printed word with a native HMM", (20, -230))
        note.node_size = "large"
        note.description = (
            f"Run Once. The printed word is {text}. The recognizer uses a pinned KNN "
            f"classifier and {'a case-sensitive lexicon' if lexicon else 'uniform transitions'}. "
            "Inspect the text, source box and native path score. Original synthetic plate."
        )
        source = add(
            "input.file",
            "source",
            "Read control plate",
            (20, 130),
            path="assets/word_plate.png",
            path_base="project",
            color_format="gray",
        )
        source.exposed_outputs = ("image",)
        roi = add(
            "region.shape",
            "roi",
            f"Crop {text}",
            (290, 40),
            shape="rectangle",
            rectangle=list(crop),
        )
        roi.exposed_outputs = ("region",)
        recognize = add(
            "cv.recognize_text_hmm",
            "recognize",
            "Read word",
            (570, 150),
            classifier_path=f"assets/{MODEL}",
            classifier_sha256=SHA256,
            lexicon=lexicon,
            transition_smoothing=SMOOTHING,
            strict_lexicon=strict,
            transition_sha256=transition_digest(transition_table(lexicon, SMOOTHING)),
            polarity=polarity,
        )
        recognize.exposed_inputs = ("image", "region")
        recognize.exposed_outputs = ("image", "text", "reads", "count")
        final = add("inspect.final_judgment", "judgment", "Judge word", (875, 250))
        final.exposed_inputs = ("value",)
        graph.connect(source.id, "image", roi.id, "image")
        graph.connect(source.id, "image", recognize.id, "image")
        graph.connect(roi.id, "region", recognize.id, "region")
        graph.connect(recognize.id, "count", final.id, "value")
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise RuntimeError(checked["issues"])
        graph.save(output / f"{filename}.json")
    finally:
        graph.close()


def build(output, classifier):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    raw = classifier.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Example classifier SHA-256 differs")
    (assets / MODEL).write_bytes(raw)
    plate, truth = make_plate()
    ok, png = cv2.imencode(".png", plate, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise OSError("Could not encode the word plate")
    (assets / "word_plate.png").write_bytes(png.tobytes())
    (output / "truth.json").write_text(
        json.dumps(truth, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    registry = builtin_registry()
    for name, text, polarity, crop in WORD_CASES:
        build_graph(output, registry, name, text, polarity, crop, LEXICON, strict=True)
    _, text, polarity, crop = WORD_CASES[0]
    build_graph(output, registry, "unconstrained_port", text, polarity, crop, [], strict=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, default=Path(__file__).parent / "assets" / MODEL)
    args = parser.parse_args()
    build(args.output, args.classifier)
