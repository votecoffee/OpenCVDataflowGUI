"""Build a photographed PCB replay with a localized rim-extension control."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
CONTROL = "assets/localized-dark-rim.png"
REASON = "radial_edge_defect_arc_exceeds_limit"


def prepare():
    source_metadata = json.loads((HERE / "sources.json").read_bytes())
    source = source_metadata["cases"][1]
    raw = (HERE / source["image"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("The held-out PCB photograph changed")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode the held-out PCB photograph")

    cx, cy = source_metadata["control"]["filled_circle"]["center"]
    y, x = np.ogrid[-cy : image.shape[0] - cy, -cx : image.shape[1] - cx]
    radius, half_angle, level = 15, 20, 16
    wedge = (x * x + y * y <= radius**2) & (x >= 0)
    wedge &= np.abs(y) <= np.tan(np.radians(half_angle)) * x
    image[wedge] = level
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 7])
    if not ok:
        raise OSError("Unable to encode the PCB rim control")
    (HERE / CONTROL).write_bytes(encoded)
    provenance = {
        "source": source["image"],
        "source_sha256": source["sha256"],
        "license": "CC BY 4.0",
        "image": CONTROL,
        "image_sha256": hashlib.sha256(encoded).hexdigest(),
        "edit": {
            "shape": "sector around the positive image X axis",
            "center_xy": [cx, cy],
            "radius_px": radius,
            "half_angle_degrees": half_angle,
            "bgr": [level] * 3,
        },
    }
    (HERE / "radial_continuity_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build():
    graph = Graph.load(HERE / "radial_opening.json", make_registry())
    try:
        source = graph.blocks["source"]
        source.parameters["paths"] = source.parameters["paths"][:2] + [CONTROL]
        source.name = "Replay both photographs and the localized edit"
        graph.blocks["credits"].description = (
            "PCB2 photographs from the VisA dataset (CC BY 4.0). The third image adds "
            "a dark sector to the second photograph. See SOURCES.md and the provenance JSON."
        )
        inspection = graph.blocks["radial"]
        inspection.name = "Limit the continuous rim defect to 30 degrees"
        inspection.parameters["maximum_defect_arc_degrees"] = 30.0
        inspection.exposed_outputs.append("pass_fraction")
        graph.blocks["render"].name = "Outline the rejected arc on the PCB"
        graph.example_note = ExampleNote(
            "Find a localized rim defect on a photographed PCB",
            "Both photos pass. A dark sector edit passes the area check and the overall spoke "
            "fraction, then fails because six consecutive spokes span 45 degrees across zero.",
        )
        validation = graph.validation_sets[0]
        validation.update(id="pcb_radial_continuity", name="PCB rim continuity controls")
        validation["cases"] = validation["cases"][:2] + [{
            "id": "localized_rim_extension",
            "path": CONTROL,
            "expectation": "must_fail",
            "preferred_fail_reason": REASON,
        }]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "radial_continuity.json")
    finally:
        graph.close()


if __name__ == "__main__":
    prepare()
    build()
