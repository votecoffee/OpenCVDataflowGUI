"""Build a working-distance check from the pinned T-LESS PrimeSense depth."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Connection, Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = "assets/depth/000220.png"
CONTROL = "assets/depth/work_range_wrong_returns.png"
REASON = "depth_return_contiguous_out_of_range"
SCALE = 0.0001


def build_control():
    raw = (HERE / SOURCE).read_bytes()
    provenance = json.loads((HERE / "provenance.json").read_bytes())
    expected = provenance["assets"][SOURCE]["sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("The original depth does not match its bundled source hash")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16 or image.shape != (540, 720):
        raise ValueError("The depth PNG must be the original uint16 PrimeSense grid")
    mask_path = HERE / "assets/mask_visib/000220_000002.png"
    mask = cv2.imdecode(np.frombuffer(mask_path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or not np.all(mask[210:230, 405:435] != 0):
        raise ValueError("The control rectangle must be wholly inside the visible-instance mask")
    patch = image[210:230, 405:435]
    if not np.all((patch >= 7000) & (patch <= 9500)):
        raise ValueError("The source control rectangle must have in-range depth")
    patch[:, :15] = 6800
    patch[:, 15:] = 10500
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 7])
    if not ok:
        raise OSError("Could not encode the working-distance control")
    (HERE / CONTROL).write_bytes(encoded)
    control_digest = hashlib.sha256(encoded).hexdigest()
    (HERE / "depth_work_range_provenance.json").write_text(
        json.dumps({
            "license": "CC BY 4.0",
            "source_depth": SOURCE,
            "source_depth_sha256": expected,
            "control": CONTROL,
            "control_sha256": control_digest,
            "meters_per_raw_sample": SCALE,
            "edits": [
                {"rectangle_xywh": [405, 210, 15, 20], "raw_depth": 6800},
                {"rectangle_xywh": [420, 210, 15, 20], "raw_depth": 10500},
            ],
        }, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return expected, control_digest


def build_project(hashes):
    registry = make_registry()
    graph = Graph.load(HERE / "depth_coverage.json", registry)
    try:
        graph.example_note = ExampleNote(
            "Screen real depth returns against the expected camera working distance",
            "Both frames have the same number of positive returns. The edited frame has "
            "600 out-of-range samples in one patch. CAD still passes on the usable surface.",
        )
        note = graph.blocks["scope"]
        note.name = "T-LESS depth working distance"
        note.description = (
            "T-LESS PrimeSense, Hodaň et al., CC BY 4.0. The second frame changes only one "
            "depth patch to finite returns at 0.68 and 1.05 m. See SOURCES.md."
        )
        depth_position = graph.blocks["depth"].position
        graph.remove("depth")
        depth = graph.add(registry.create(
            "input.file", block_id="depth", parameters={
                "path_base": "project", "source_mode": "files", "paths": [SOURCE, CONTROL],
                "color_format": "gray", "pixel_depth": "uint16",
            },
        ))
        depth.name, depth.position = "Replay raw PrimeSense depth", depth_position
        depth.exposed_outputs = ["image", "ticket"]
        graph.blocks["color"].exposed_inputs = ["ticket"]
        graph.blocks["color"].ticket_settings = {"mode": "external", "value": 1}
        # The filmstrip uses the first file source for a shared ticket.
        graph.blocks = {depth.id: graph.blocks.pop(depth.id), **graph.blocks}
        coverage = graph.blocks["coverage"]
        coverage.name = "Check the 0.70–0.95 m working distance"
        coverage.parameters.update(
            check_work_range=True, minimum_depth_m=0.70, maximum_depth_m=0.95,
            input_units="m", units_per_sample=SCALE, maximum_out_of_range_component_pixels=300,
        )
        coverage.exposed_outputs = [
            "depth", "valid_mask", "missing_mask", "out_of_range_mask", "report", "result_graphics",
        ]
        backproject = graph.blocks["backproject"]
        backproject.parameters["units_per_sample"] = SCALE
        backproject.name = "Backproject only in-range returns"
        preview = graph.add(registry.create(
            "cv.colorize_scalar", block_id="depth_view",
            parameters={
                "colormap": "bone", "range_mode": "fixed", "minimum": 6500, "maximum": 11000,
            },
        ))
        preview.name, preview.position = "Display the raw working distance", [355, -55]
        preview.exposed_inputs, preview.exposed_outputs = ["image"], ["image"]
        graph.blocks["gap_overlay"].name = "Locate the rejected patch on the depth grid"

        for wire in (
            ("color", "ticket", "mask", "ticket"),
            ("color", "ticket", "cad", "ticket"),
            ("mask", "image", "backproject", "mask"),
            ("coverage", "depth", "gap_overlay", "image"),
        ):
            graph.connections.remove(Connection(*wire))
        for wire in (
            ("depth", "ticket", "color", "ticket"),
            ("depth", "ticket", "mask", "ticket"),
            ("depth", "ticket", "cad", "ticket"),
            ("depth", "image", "coverage", "depth"),
            ("coverage", "valid_mask", "backproject", "mask"),
            ("depth", "image", "depth_view", "image"),
            ("depth_view", "image", "gap_overlay", "image"),
        ):
            graph.connect(*wire)
        cases = ((SOURCE, None), (CONTROL, REASON))
        manifest_cases = [
            {
                "id": Path(name).stem, "path": name, "image_sha256": digest,
                "expectation": "must_fail" if reason else "must_pass",
                **({"preferred_fail_reason": reason} if reason else {}),
            }
            for (name, reason), digest in zip(cases, hashes, strict=True)
        ]
        graph.validation_sets = [{
            "id": "tless_work_range", "name": "T-LESS working-distance controls",
            "source": "depth", "judgment": "judgment", "state_mode": "isolated",
            "allow_outputs": False, "cases": manifest_cases,
        }]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "depth_work_range.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_project(build_control())
