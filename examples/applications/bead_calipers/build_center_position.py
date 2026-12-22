"""Build the position replay and measure weld centers against publisher masks."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE_PROJECT = HERE / "guided_search.json"
PROJECT = HERE / "center_position.json"
CENTER_TOLERANCE_PX = 8.0
CENTER_REASON = "bead_center_offset_out_of_tolerance"


def _labeled_centers(photo, calipers):
    """Read reference center offsets on the nominal vertical scans."""
    source = photo.with_name(photo.stem + "_mask.png").read_bytes()
    mask = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_GRAYSCALE)
    start, end = (calipers.parameters[name] for name in ("start", "end"))
    if mask is None or start[0] != end[0] or start[1] >= end[1]:
        raise ValueError("Expected a readable reference mask and downward vertical scans")
    span = calipers.parameters["scan_span"]
    offsets = np.linspace(-span / 2, span / 2, calipers.parameters["scan_count"])
    midpoint = (start[1] + end[1]) / 2
    centers = []
    for x in np.rint(start[0] - offsets).astype(int):
        rows = np.flatnonzero(mask[:, x])
        if (
            not rows.size or np.any(np.diff(rows) != 1)
            or not start[1] < rows[0] <= rows[-1] < end[1]
        ):
            raise ValueError(f"Expected a single labeled weld crossing at column {x}: {photo.name}")
        centers.append(float((rows[0] + rows[-1]) / 2 - midpoint))
    return centers, hashlib.sha256(source).hexdigest()


def build(registry):
    graph = Graph.load(SOURCE_PROJECT, registry)
    try:
        source, calipers, judge = (graph.blocks[key] for key in ("source", "calipers", "judge"))
        first, setup, last = source.parameters["paths"]
        paths = [setup, first, last]
        source.parameters["paths"] = paths
        labeled_setup, _ = _labeled_centers(HERE / setup, calipers)
        target = float(np.median(labeled_setup))
        calipers.parameters.update(
            target_center_offset=target, max_center_offset=CENTER_TOLERANCE_PX,
        )
        calipers.name = "Check bead width and taught center"
        judge.name = "Record weld width and position"
        graph.blocks["review"].name = "Show target centers and measured edges"
        graph.example_note = ExampleNote(
            "Weld bead width and lateral position",
            "Teach the target from the median of the labeled setup centers. "
            "Run three real weld photographs through the same width and position limits. "
            "The held-out captures have acceptable widths and displaced centers.",
        )
        graph.validation_sets = [{
            "id": "weld_center_position",
            "name": "Weld width and center position",
            "source": source.id,
            "judgment": judge.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {"id": Path(setup).stem, "path": setup, "expectation": "must_pass"},
                *(
                    {
                        "id": Path(path).stem, "path": path, "expectation": "must_fail",
                        "preferred_fail_reason": CENTER_REASON,
                    }
                    for path in (first, last)
                ),
            ],
        }]
        validity = validate_graph(graph)
        if not validity["valid"]:
            raise ValueError(validity["issues"])
        graph.save(PROJECT)
        return target
    finally:
        graph.close()


def score(registry, target):
    graph = Graph.load(PROJECT, registry)
    try:
        calipers = graph.blocks["calipers"]
        rows = []
        for relative in graph.blocks["source"].parameters["paths"]:
            photo = HERE / relative
            reference, mask_digest = _labeled_centers(photo, calipers)
            graph.run()
            result = calipers.last_result
            if result is None or any("width" not in row for row in result.outputs["measurements"]):
                raise ValueError(calipers.error or f"Expected paired edges in {photo.name}")
            scans = result.outputs["measurements"]
            detected = [row["center_offset"] for row in scans]
            compared = [
                {
                    "scan": row["scan"],
                    "width_px": round(row["width"], 3),
                    "reference_center_offset_px": label,
                    "measured_center_offset_px": round(offset, 3),
                    "center_error_from_target_px": round(row["center_error"], 3),
                    "width_in_tolerance": row["width_in_tolerance"],
                    "center_in_tolerance": row["center_in_tolerance"],
                }
                for row, label, offset in zip(scans, reference, detected, strict=True)
            ]
            final = graph.blocks["judge"].last_result.outputs["judgment"]
            rows.append({
                "image": photo.name,
                "image_sha256": hashlib.sha256(photo.read_bytes()).hexdigest(),
                "reference_mask_sha256": mask_digest,
                "reference_center_median_px": float(np.median(reference)),
                "measured_center_median_px": round(float(np.median(detected)), 3),
                "center_mae_to_reference_px": round(float(np.mean(np.abs(
                    np.subtract(detected, reference),
                ))), 3),
                "widths_in_tolerance": sum(row["width_in_tolerance"] for row in scans),
                "centers_in_tolerance": sum(row["center_in_tolerance"] for row in scans),
                "judgment": final,
                "scans": compared,
            })
        return {
            "opencv": cv2.__version__, "target_center_offset_px": target,
            "center_tolerance_px": CENTER_TOLERANCE_PX, "captures": rows,
        }
    finally:
        graph.close()


if __name__ == "__main__":
    registry = make_registry()
    target = build(registry)
    report = score(registry, target)
    (HERE / "center_position_evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
