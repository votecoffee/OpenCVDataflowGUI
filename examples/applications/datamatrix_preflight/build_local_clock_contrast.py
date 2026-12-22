"""Build a localized-contrast control from the pinned Data Matrix photograph."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
CONTROL = "assets/04_weak_clock_patch.png"
REASON = "datamatrix_clock_pair_contrast"
CORNERS = [[23, 194], [23, 23], [137, 37], [136, 202]]
MODULE_PATCH = [[4, -0.2], [8, -0.2], [8, 1], [4, 1]]


def build_asset():
    provenance = json.loads((HERE / "provenance.json").read_bytes())
    source = provenance["assets"][0]
    original = (HERE / source["file"]).read_bytes()
    if hashlib.sha256(original).hexdigest() != source["sha256"]:
        raise ValueError("The attributed Data Matrix photograph changed")
    image = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode the clear photograph")

    matrix = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [14, 0], [14, 14], [0, 14]]), np.float32(CORNERS),
    )
    patch = cv2.perspectiveTransform(np.float32([MODULE_PATCH]), matrix)[0]
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(patch * 16).astype(np.int32), 255, shift=4)
    alpha, midgray = 0.42, 128
    compressed = cv2.convertScaleAbs(image, alpha=alpha, beta=midgray * (1 - alpha))
    image[mask != 0] = compressed[mask != 0]
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not encode the local contrast control")
    (HERE / CONTROL).write_bytes(encoded)
    edit_record = {
        "publisher": provenance["publisher"],
        "dataset": provenance["dataset"],
        "license": provenance["license"],
        "publisher_license": provenance["publisher_license"],
        "source": source["file"],
        "source_sha256": source["sha256"],
        "image": CONTROL,
        "image_sha256": hashlib.sha256(encoded).hexdigest(),
        "module_grid": [14, 14],
        "symbol_corners": CORNERS,
        "patch_module_coordinates": MODULE_PATCH,
        "transform_inside_patch": {"scale": alpha, "blend_toward_gray_level": midgray},
    }
    (HERE / "local_clock_contrast_provenance.json").write_text(
        json.dumps(edit_record, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build_project():
    graph = Graph.load(HERE / "project.json", make_registry())
    try:
        replay = graph.blocks["replay"]
        replay.parameters["paths"] = replay.parameters["paths"][:1] + [CONTROL]
        replay.name = "Replay the photograph and local contrast edit"
        check = graph.blocks["check"]
        check.parameters["minimum_clock_pair_contrast"] = 0.38
        check.name = "Check pooled contrast and neighboring clock modules"
        graph.blocks["credits"].description = (
            "Dynamsoft Skewed Data Matrix, CC BY 4.0. A controlled edit reduces contrast on a "
            "small patch of the photographed clock edge. Both captures still decode case-165."
        )
        graph.example_note = ExampleNote(
            "Find a weak clock pattern on a readable Data Matrix label",
            "Both images pass the pooled contrast check. The edited photo fails on four "
            "neighboring module pairs, which the filmstrip marks on the original image grid.",
        )
        validation = graph.validation_sets[0]
        validation.update(id="datamatrix_clock_contrast", name="Data Matrix clock contrast")
        validation["cases"] = validation["cases"][:1] + [{
            "id": "local_clock_contrast",
            "path": CONTROL,
            "expectation": "must_fail",
            "preferred_fail_reason": REASON,
        }]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "local_clock_contrast.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_asset()
    build_project()
