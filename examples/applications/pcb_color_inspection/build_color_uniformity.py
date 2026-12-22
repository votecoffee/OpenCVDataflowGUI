"""Create lightness-variation controls on a pinned VisA PCB photograph."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from build_local_color import HERE, SOURCE, SOURCE_SHA256

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.color_measurement import image_lab
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

RECTANGLE = [339, 103, 20, 13]
LIMIT = 12.0
EDITS = {
    "assets/uniformity_low_variation.png": (4, None),
    "assets/uniformity_mottled.png": (12, "color_zone_nonuniform"),
}


def build_assets():
    original = (HERE / SOURCE).read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise ValueError("The attributed VisA photograph differs from the reviewed source")
    image = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode the source PCB photograph")
    x, y, width, height = RECTANGLE
    bounds = np.s_[y:y + height, x:x + width]
    lab = image_lab(image)[bounds]
    signs = np.where((np.indices((height, width)).sum(axis=0) % 2) == 0, 1, -1)
    provenance = {
        "source": SOURCE, "source_sha256": SOURCE_SHA256, "license": "CC BY 4.0",
        "edit_rectangle_xywh": RECTANGLE, "first_pixel_lightness_sign": 1, "controls": {},
    }
    for name, (amplitude, _) in EDITS.items():
        changed = lab.copy()
        changed[..., 0] = np.clip(lab[..., 0] + amplitude * signs, 0, 100)
        bgr = cv2.cvtColor(changed, cv2.COLOR_Lab2BGR)
        pixels = image.copy()
        pixels[bounds] = np.rint(np.clip(bgr, 0, 1) * 255).astype(np.uint8)
        ok, encoded = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise OSError(f"Could not encode {name}")
        output = encoded.tobytes()
        (HERE / name).write_bytes(output)
        provenance["controls"][name] = {
            "alternating_lightness_amplitude": amplitude,
            "sha256": hashlib.sha256(output).hexdigest(),
        }
    (HERE / "uniformity_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build_project():
    graph = Graph.load(HERE / "local_color.json", make_registry())
    try:
        replay, check = (graph.blocks[key] for key in ("replay", "material_check"))
        replay.name = "Replay PCB captures and lightness variation"
        replay.parameters["paths"] = replay.parameters["paths"][:2] + list(EDITS)
        right = next(
            zone for zone in check.parameters["zones"] if zone["name"] == "Right solder mask"
        )
        if right["rectangle"] != RECTANGLE:
            raise ValueError("The right solder-mask recipe no longer matches the control rectangle")
        right["maximum_lab_stddev"] = [LIMIT, None, None]
        check.name = "Check PCB mean, local color and uniformity"
        graph.blocks["review"].name = "Show solder mask variation"
        graph.blocks["credit"].description = (
            "VisA PCB2, ECCV 2022, CC BY 4.0. The two controls vary Lab lightness at alternating "
            "pixels in the right solder-mask zone. See SOURCES.md and uniformity_provenance.json."
        )
        graph.example_note = ExampleNote(
            "Check variation that can cancel in the mean",
            "Compare two separate PCB photographs and two lightness-variation controls. The "
            "whole zone and every tile pass color matching while the strong variation fails.",
        )
        validation = graph.validation_sets[0]
        validation.update(id="pcb_uniformity", name="PCB color uniformity controls")
        validation["cases"] = validation["cases"][:2] + [
            {
                "id": Path(name).stem, "path": name,
                "expectation": "must_fail" if reason else "must_pass",
                **({"preferred_fail_reason": reason} if reason else {}),
            }
            for name, (_, reason) in EDITS.items()
        ]
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        graph.save(HERE / "color_uniformity.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_assets()
    build_project()
