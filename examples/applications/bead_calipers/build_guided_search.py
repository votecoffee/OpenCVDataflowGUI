"""Build a guided search replay and compare picked edges with publisher masks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "project.json"
GUIDED = HERE / "guided_search.json"
FIRST_WINDOW = [0.05, 0.46]
SECOND_WINDOW = [0.68, 1.0]


def build_guided(registry):
    graph = Graph.load(BASELINE, registry)
    try:
        source, calipers = graph.blocks["source"], graph.blocks["calipers"]
        source.exposed_outputs = ["image"]
        calipers.name = "Measure inside the two edge search bands"
        calipers.parameters.update(
            first_edge_window=FIRST_WINDOW,
            second_edge_window=SECOND_WINDOW,
        )
        calipers.exposed_inputs = ["image"]
        calipers.exposed_outputs = ["measurements", "mean_width", "pass_fraction", "overlay"]
        review = graph.add(registry.create("output.filmstrip_image", block_id="review"))
        review.name = "Show guided edges in filmstrip"
        review.position = [690, 210]
        judge = graph.add(registry.create("inspect.final_judgment", block_id="judge"))
        judge.name = "Record guided width judgment"
        judge.position = [690, 15]
        judge.exposed_inputs, judge.exposed_outputs = ["value"], ["judgment"]
        graph.connect(calipers.id, "overlay", review.id, "image")
        graph.connect(calipers.id, "measurements", judge.id, "value")
        graph.example_note = ExampleNote(
            "Guided calipers on three real weld photographs",
            "Find the paired boundaries in separate search bands and judge the measured widths. "
            "Compare the same scan geometry with the unrestricted companion project.",
        )
        graph.validation_sets = [{
            "id": "guided_weld_widths",
            "name": "Guided weld widths",
            "source": source.id,
            "judgment": judge.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {"id": Path(path).stem, "path": path, "expectation": "must_pass"}
                for path in source.parameters["paths"]
            ],
        }]
        validity = validate_graph(graph)
        if not validity["valid"]:
            raise ValueError(validity["issues"])
        graph.save(GUIDED)
    finally:
        graph.close()


def compare_frame(mask, calipers):
    """Score vertical calipers using the contiguous label at the nearest pixel column."""
    (x, start), (end_x, end) = (calipers.parameters[name] for name in ("start", "end"))
    if x != end_x or start >= end:
        raise ValueError("This measurement audit expects the example's downward vertical scans")
    result = calipers.last_result
    rows = result.outputs["measurements"]
    edge_errors, width_errors = [], []
    labeled = 0
    for row in rows:
        column = int(np.rint(x - row["scan_offset"]))
        foreground = np.flatnonzero(mask[:, column])
        if (
            not foreground.size or np.any(np.diff(foreground) != 1)
            or not start < foreground[0] <= foreground[-1] < end
        ):
            continue
        labeled += 1
        if "edges" not in row:
            continue
        first, second = foreground[0] - 0.5, foreground[-1] + 0.5
        picked_first, picked_second = (point[1] for point in row["edges"])
        edge_errors.extend((abs(picked_first - first), abs(picked_second - second)))
        width_errors.append(abs(row["width"] - (second - first)))
    return {
        "labeled_scans": labeled,
        "compared_scans": len(width_errors),
        "passing_scans": sum(row["reason"] is None for row in rows),
        "edge_mae_px": round(float(np.mean(edge_errors)), 3) if edge_errors else None,
        "width_mae_px": round(float(np.mean(width_errors)), 3) if width_errors else None,
    }


def score(project, registry):
    graph = Graph.load(project, registry)
    summary = []
    try:
        source = graph.blocks["source"]
        calipers = graph.blocks["calipers"]
        for relative in source.parameters["paths"]:
            photo = HERE / relative
            mask_path = photo.with_name(photo.stem + "_mask.png")
            pixels = np.frombuffer(mask_path.read_bytes(), np.uint8)
            mask = cv2.imdecode(pixels, cv2.IMREAD_GRAYSCALE)
            graph.run()
            if mask is None or calipers.last_result is None:
                raise ValueError(calipers.error or f"Cannot read {mask_path}")
            summary.append({"image": photo.name, **compare_frame(mask, calipers)})
    finally:
        graph.close()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Refresh the mask comparison")
    args = parser.parse_args()
    registry = make_registry()
    build_guided(registry)
    if args.report:
        report = {
            "opencv": cv2.__version__,
            "first_edge_window": FIRST_WINDOW,
            "second_edge_window": SECOND_WINDOW,
            "unrestricted": score(BASELINE, registry),
            "guided": score(GUIDED, registry),
        }
        (HERE / "guided_evaluation.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
