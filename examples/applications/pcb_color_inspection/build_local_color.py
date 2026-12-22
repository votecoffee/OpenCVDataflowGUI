"""Build local PCB color-disagreement and glare controls from a pinned photograph."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = "assets/visa-pcb2-0621.png"
SOURCE_SHA256 = "13daf00298a1da4792230c28f011b37f5203d775837fab75afde514d07e5f248"
TINT = "assets/local_amber_mask.png"
GLARE = "assets/local_glare_mask.png"
CONTROLS = {
    TINT: "color_zone_tile_delta_e",
    GLARE: "color_zone_tile_insufficient_pixels",
}


def build_assets():
    raw = (HERE / SOURCE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The attributed held-out photograph differs from its source hash")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode the held-out photograph")

    tint, glare = image.copy(), image.copy()
    patch = tint[104:109, 344:349]
    amber = np.uint8([36, 124, 178])
    patch[:] = cv2.addWeighted(patch, 0.40, np.broadcast_to(amber, patch.shape), 0.60, 0)
    glare[103:109, 339:344] = 255
    provenance = {
        "source": SOURCE, "source_sha256": SOURCE_SHA256, "license": "CC BY 4.0",
        "credit": "SOURCES.md", "controls": [],
    }
    for name, sample, change in (
        (TINT, tint, {"rectangle": [344, 104, 5, 5], "blend_bgr": amber.tolist(), "weight": 0.60}),
        (GLARE, glare, {"rectangle": [339, 103, 5, 6], "fill_bgr": [255, 255, 255]}),
    ):
        ok, encoded = cv2.imencode(".png", sample, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise OSError(f"Could not encode {name}")
        (HERE / name).write_bytes(encoded)
        provenance["controls"].append({
            "file": name, "sha256": hashlib.sha256(encoded).hexdigest(), "change": change,
        })
    (HERE / "local_color_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build_project():
    graph = Graph.load(HERE / "project.json", make_registry())
    try:
        replay = graph.blocks["replay"]
        replay.name = "Replay both PCB photos and the localized controls"
        replay.parameters["paths"] = replay.parameters["paths"][:2] + list(CONTROLS)
        check = graph.blocks["material_check"]
        check.name = "Check zone color and small patches"
        zones = check.parameters["zones"]
        right_zone = next(zone for zone in zones if zone["name"] == "Right solder mask")
        right_zone["tiles"] = {"grid": [4, 2], "maximum_delta_e": 22.0}
        graph.blocks["review"].name = "Show failed tiles in the camera image"
        graph.blocks["credit"].description = (
            "VisA PCB2, ECCV 2022, CC BY 4.0. Two original photographs and two localized edits "
            "of the second photo. See SOURCES.md and local_color_provenance.json."
        )
        graph.example_note = ExampleNote(
            "Find small material color and glare faults on a photographed PCB",
            "The full-zone Lab and coverage limits pass in all four captures. "
            "A 4 × 2 tile grid reveals one wrong-color patch and one unobserved patch.",
        )
        validation = graph.validation_sets[0]
        validation.update(id="pcb_local_color", name="PCB local color controls")
        validation["cases"] = validation["cases"][:2] + [
            {
                "id": Path(name).stem, "path": name, "expectation": "must_fail",
                "preferred_fail_reason": reason,
            }
            for name, reason in CONTROLS.items()
        ]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "local_color.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_assets()
    build_project()
