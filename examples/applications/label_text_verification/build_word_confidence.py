"""Build a photographed tracking-label replay with a lower-confidence exact read."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = "assets/IMG_8745.jpg"
SOURCE_SHA256 = "b3978a7bc56d42d4f24cde0261d8b9a359b2be62021cf5bbb8ffff32b0c9b8a6"
CONTROL = "assets/blurred_print_confidence.png"
REASON = "label_word_confidence_below_minimum"


def build_control():
    raw = (HERE / SOURCE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The pinned shipping-label photograph changed")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[0] < 1160 or image.shape[1] < 1180:
        raise ValueError("The photograph is too small for the control crop")
    printed = image[1047:1079, 489:831]
    printed[:] = cv2.GaussianBlur(printed, (0, 0), 1.8)
    crop = image[470:1160, 190:1180]
    ok, encoded = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 7])
    if not ok:
        raise OSError("Could not encode the confidence control")
    (HERE / CONTROL).write_bytes(encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    (HERE / "word_confidence_provenance.json").write_text(
        json.dumps({
            "dataset": "Dynamsoft UPS Synthetic Shipping Label Dataset",
            "license": "CC BY 4.0", "attribution": "SOURCES.md",
            "source": SOURCE, "source_sha256": SOURCE_SHA256,
            "control": CONTROL, "control_sha256": digest,
            "blur_rectangle_xywh": [489, 1047, 342, 32],
            "gaussian_sigma_px": 1.8,
            "output_crop_xywh": [190, 470, 990, 690],
        }, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return digest


def build_project(digest):
    graph = Graph.load(HERE / "mismatch_review.json", make_registry())
    try:
        source = graph.blocks["replay"]
        source.name = "Replay labels and the low-confidence control"
        source.parameters["paths"].insert(1, CONTROL)
        tool = graph.blocks["label_check"]
        tool.name = "Verify printed text and word confidence"
        compare = tool.graph.blocks["compare"]
        compare.name = "Check equality and minimum word score"
        compare.parameters["minimum_word_confidence"] = 0.85
        graph.blocks["review"].name = "Show uncertain and disagreeing words"
        graph.blocks["credits"].description += (
            " A localized blur leaves one exact read below the 0.85 word score limit."
        )
        graph.example_note = ExampleNote(
            "Hold a readable tracking label when one OCR word has low confidence",
            "The blur control still matches the barcode exactly. "
            "Its 50 word is highlighted because its Tesseract score is below 0.85.",
        )
        validation = graph.validation_sets[0]
        validation.update(id="tracking_word_confidence", name="Tracking label word confidence")
        validation["cases"].insert(1, {
            "id": Path(CONTROL).stem, "path": CONTROL, "image_sha256": digest,
            "expectation": "must_fail", "preferred_fail_reason": REASON,
        })
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "word_confidence.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_project(build_control())
