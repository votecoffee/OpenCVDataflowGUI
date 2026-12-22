"""Compose radial edge sampling and an independent center check on a VisA PCB."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Connection, Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
EDITS = {
    "assets/rim_centered.png": (0, None),
    "assets/rim_shifted.png": (3, "circle_center_out_of_tolerance"),
}


def build_assets():
    original = json.loads((HERE / "sources.json").read_bytes())
    source = original["cases"][1]
    raw = (HERE / source["image"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("The reviewed PCB photograph changed")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode the held-out PCB photograph")
    fill = original["control"]["filled_circle"]
    cx, cy = fill["center"]
    cv2.circle(image, (cx, cy), fill["radius"], fill["bgr"], thickness=-1)
    provenance = {
        "source": source["image"], "source_sha256": source["sha256"], "license": "CC BY 4.0",
        "removed_aperture": fill, "new_radius_px": 9, "new_bgr": [16, 16, 16], "controls": {},
    }
    for filename, (dx, _) in EDITS.items():
        control = image.copy()
        cv2.circle(control, (cx + dx, cy), 9, (16, 16, 16), thickness=-1)
        ok, encoded = cv2.imencode(".png", control, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise OSError(f"Could not encode {filename}")
        data = encoded.tobytes()
        (HERE / filename).write_bytes(data)
        provenance["controls"][filename] = {
            "center_xy_px": [cx + dx, cy], "sha256": hashlib.sha256(data).hexdigest(),
        }
    (HERE / "rim_center_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build_project():
    registry = make_registry()
    graph = Graph.load(HERE / "radial_opening.json", registry)
    try:
        source, radial, verdict, render, strip = (
            graph.blocks[key] for key in ("source", "radial", "verdict", "render", "filmstrip")
        )
        source.name = "Replay original and translated opening rims"
        source.parameters["paths"] = source.parameters["paths"][:2] + list(EDITS)
        radial.exposed_outputs.append("points")
        fit = graph.add(registry.create("inspect.fit_circle_arc", block_id="rim_fit", parameters={
            "method": "least_squares", "path": "closed", "minimum_inliers": 32,
            "minimum_span_degrees": 270, "maximum_gap_degrees": 70,
            "minimum_radius": 6, "maximum_radius": 11, "maximum_rmse": 1,
            "maximum_center_offset": 1.5, "sample_limit": 0,
        }))
        fit.name = "Fit rim and check its taught center"
        fit.position = [1360, 100]
        fit.exposed_inputs = ["points", "image", "reference_pose"]
        fit.exposed_outputs = ["measurements", "center_error", "result_graphics"]
        verdict.position = [1705, 45]
        verdict.name = "Record rim fit and position verdict"
        render.position = [1705, 345]
        render.name = "Overlay the fitted rim and both centers"
        render.exposed_inputs.append("graphics_3")
        strip.position = [2050, 345]
        graph.connections.remove(Connection("radial", "report", "verdict", "value"))
        for wire in (
            ("radial", "points", fit.id, "points"),
            ("source", "image", fit.id, "image"),
            ("board", "pose", fit.id, "reference_pose"),
            (fit.id, "measurements", "verdict", "value"),
            (fit.id, "result_graphics", "render", "graphics_3"),
        ):
            graph.connect(*wire)
        graph.blocks["credits"].description = (
            "VisA PCB2, ECCV 2022, CC BY 4.0. Two photographs and two edited apertures of the "
            "same radius. See SOURCES.md and rim_center_provenance.json."
        )
        graph.example_note = ExampleNote(
            "Check the fitted rim against a taught PCB datum",
            "Both edited circles have the same radius and all spokes in range. Only the "
            "translated opening exceeds the 1.5 px center tolerance.",
        )
        [validation] = graph.validation_sets
        validation.update(id="pcb_rim_center", name="PCB rim center controls")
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
        graph.save(HERE / "rim_center.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_assets()
    build_project()
