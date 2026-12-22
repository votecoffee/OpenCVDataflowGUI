"""Build separated and adjacent low-contrast bands on a photographed label."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from build_example import ASSETS, HERE, PHOTO_HASHES

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote
from opencv_dataflow.toolblocks import ParameterBinding

BASELINE = "01_clear_photo.jpg"
RANGES = {
    "06_separated_weak_scans.png": [(425, 432), (464, 473)],
    "07_adjacent_weak_scans.png": [(433, 454)],
}
REASON = "code_preflight_rejected_scan_run"


def build_assets():
    raw = (ASSETS / BASELINE).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PHOTO_HASHES["IMG_8745.jpg"]:
        raise ValueError("The reviewed Dynamsoft photograph has changed")
    photo = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError("Cannot decode the shipping label photo")
    cropped = photo[505:1080, 170:1250]
    provenance = {
        "source_image": BASELINE, "source_sha256": digest, "source_license": "CC BY 4.0",
        "crop_xywh": [170, 505, 1080, 575], "edit_column_slice": [80, 910],
        "edit_gain": 0.33, "edit_bias": 85, "controls": {},
    }
    for name, ranges in RANGES.items():
        image = cropped.copy()
        for start, stop in ranges:
            band = cropped[start:stop, 80:910].astype(np.float32)
            image[start:stop, 80:910] = np.rint(band * 0.33 + 85).astype(np.uint8)
        ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not ok:
            raise ValueError(f"Cannot encode {name}")
        payload = encoded.tobytes()
        (ASSETS / name).write_bytes(payload)
        provenance["controls"][name] = {
            "edit_row_slices": ranges, "sha256": hashlib.sha256(payload).hexdigest(),
        }
    (HERE / "scan_run_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build_project():
    graph = Graph.load(HERE / "project.json", make_registry())
    try:
        source, tool, judge = (graph.blocks[key] for key in ("replay", "preflight", "judge"))
        source.name = "Replay photographed label and weak bands"
        source.parameters["paths"] = [f"assets/{name}" for name in (BASELINE, *RANGES)]
        tool.name = "Check adjacent weak scans in the tracking code"
        tool.update_interface(
            tool.input_bindings, tool.output_bindings, graph,
            parameter_bindings={
                **tool.parameter_bindings,
                "maximum_rejected_scan_run": ParameterBinding("check", "maximum_rejected_scan_run"),
            },
        )
        tool.exposed_outputs = ["report", "overlay", "decoded_count"]
        tool.parameters.update(
            scanlines=9, target_prefix="1Z", minimum_passing_scan_fraction=0.75,
            maximum_rejected_scan_run=1,
        )
        graph.blocks["credits"].description = (
            "UPS Synthetic Shipping Label Dataset, creator G (Dynamsoft), CC BY 4.0. "
            "Two crops from the same photograph have controlled low-contrast bands."
        )
        graph.example_note = ExampleNote(
            "Find consecutive weak profiles in a readable Code 128 symbol",
            "Compare separated and adjacent contrast failures on a photographed shipping label. "
            "Both controls still decode and have seven of nine scans passing.",
        )
        validation_cases = []
        for name in (BASELINE, *RANGES):
            adjacent = name == "07_adjacent_weak_scans.png"
            validation_cases.append({
                "id": Path(name).stem, "path": f"assets/{name}",
                "expectation": "must_fail" if adjacent else "must_pass",
                **({"preferred_fail_reason": REASON} if adjacent else {}),
            })
        graph.validation_sets = [{
            "id": "code128_scan_runs", "name": "Code 128 consecutive scan controls",
            "source": source.id, "judgment": judge.id, "state_mode": "isolated",
            "allow_outputs": False, "cases": validation_cases,
        }]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "scan_runs.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_assets()
    build_project()
