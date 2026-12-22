"""Build equal-area missing-mask controls with different spans on a VisA PCB."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from build_example import ASSETS, BACKGROUND, HERE, SOURCE_SHA256

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

ORIGINAL = "visa-pcb2-0000.png"
CONTROLS = {
    "compact_span.png": ((99, 99, 14, 14), None),
    "horizontal_span.png": ((99, 99, 38, 8), "mask_missing_component_size_above_limit"),
    "vertical_span.png": ((132, 138, 8, 38), "mask_missing_component_size_above_limit"),
}


def build_assets():
    data = (ASSETS / ORIGINAL).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("The reviewed VisA photo has changed")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode the source PCB photo")
    provenance = {"source_sha256": SOURCE_SHA256, "license": "CC BY 4.0", "controls": {}}
    for filename, ((x, y, w, h), _) in CONTROLS.items():
        edited = image.copy()
        edited[y:y+h, x:x+w] = BACKGROUND
        ok, encoded = cv2.imencode(".png", edited)
        if not ok:
            raise OSError(f"Could not encode {filename}")
        data = encoded.tobytes()
        (ASSETS / filename).write_bytes(data)
        provenance["controls"][filename] = {
            "edited_xywh_px": [x, y, w, h], "replacement_bgr": BACKGROUND,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    (HERE / "defect_span_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build_project():
    graph = Graph.load(HERE / "project.json", make_registry())
    try:
        photo, compare, judge = (graph.blocks[key] for key in ("photo", "compare", "judge"))
        photo.name = "Replay compact and narrow PCB marks"
        cases = {ORIGINAL: None, **{name: reason for name, (_, reason) in CONTROLS.items()}}
        photo.parameters["paths"] = [f"assets/{name}" for name in cases]
        compare.parameters["maximum_missing_component_size"] = [20, 20]
        compare.name = "Check PCB defect areas, widths and heights"
        graph.blocks["credit"].description += (
            " The three edited controls replace defined rectangles of the original photograph."
        )
        graph.example_note = ExampleNote(
            "Separate defect area from width and height",
            "Compare a compact mark with two narrow marks. Each measures the same missing "
            "area after tolerance, but the narrow marks exceed an image-axis size limit.",
        )
        graph.validation_sets = [{
            "id": "pcb_defect_spans", "name": "PCB defect size controls",
            "source": photo.id, "judgment": judge.id, "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": Path(name).stem, "path": f"assets/{name}",
                    "expectation": "must_fail" if reason else "must_pass",
                    **({"preferred_fail_reason": reason} if reason else {}),
                }
                for name, reason in cases.items()
            ],
        }]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "defect_spans.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_assets()
    build_project()
