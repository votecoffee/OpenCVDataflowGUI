"""Build a tray footprint replay from the existing T-LESS cutout."""

import argparse
import json

import cv2
import numpy as np
from build_example import (
    ASSETS,
    CASES,
    CENTERS,
    HERE,
    add,
    build_toolblock,
    part_cutout,
    render_tray,
    write_png,
)

from opencv_dataflow.assistant_api import ProjectSession, make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

FOOTPRINT = [-34, -36, 68, 72]
MINIMUM_CLEARANCE = 6.0
SHIFTS = {"05_near_rim": 18, "06_overhang": 34}
CONTROLS = {
    "01_pass": None,
    "05_near_rim": "fixture.footprint_clearance",
    "06_overhang": "fixture.footprint_clearance",
    "02_wrong_angle": "fixture.angle_out_of_range",
}


def build_project(registry):
    part = part_cutout()
    for name, shift in SHIFTS.items():
        x, y = CENTERS[0]
        locations = ((x + shift, y), *CENTERS[1:])
        tray = render_tray(part, CASES["01_pass"], locations)
        write_png(ASSETS / f"{name}.png", tray)

    graph = Graph()
    graph.bind_project_dir(HERE)
    graph.example_note = ExampleNote(
        "Check tray clearance using each part's projected footprint",
        "Compare a centered part, a narrow positive clearance, a rim overhang and a wrong angle.",
    )
    reference = cv2.imdecode(np.frombuffer((ASSETS / "reference.png").read_bytes(), np.uint8), 1)
    source = add(
        graph, registry, "input.file", "replay", "Replay tray clearance controls",
        (0, 55), source_mode="files", path_base="project",
        paths=[f"assets/{name}.png" for name in CONTROLS],
    )
    source.exposed_outputs = ["image"]
    tool = graph.add(build_toolblock(registry, reference))
    tool.name = "Verify tray orientation and footprint"
    tool.exposed_outputs = ["image", "report", "result_graphics"]
    tool.parameters.update(footprint=FOOTPRINT, minimum_clearance=MINIMUM_CLEARANCE)
    judge = add(
        graph, registry, "inspect.final_judgment", "judge", "Record tray decision", (660, 25),
    )
    judge.exposed_inputs, judge.exposed_outputs = ["value"], ["judgment"]
    overlay = add(
        graph, registry, "cv.overlay_result_graphics", "overlay", "Draw pocket and part footprints",
        (660, 215),
    )
    overlay.exposed_inputs = ["image", "graphics_1"]
    review = add(
        graph, registry, "output.filmstrip_image", "review", "Show footprint verdicts", (1010, 215),
    )
    note = add(graph, registry, "layout.comment", "credits", "T-LESS source photograph", (0, 350))
    note.node_size = "large"
    note.description = (
        "T-LESS object 29, Hodaň et al., CC BY 4.0. The four captures use the same real "
        "cutout on a controlled tray. Two move the upper-left part toward its pocket rim."
    )
    graph.connect(source.id, "image", tool.id, "image")
    graph.connect(tool.id, "report", judge.id, "value")
    graph.connect(tool.id, "image", overlay.id, "image")
    graph.connect(tool.id, "result_graphics", overlay.id, "graphics_1")
    graph.connect(overlay.id, "image", review.id, "image")
    graph.validation_sets = [{
        "id": "tray_footprint_controls",
        "name": "Tray footprint controls",
        "source": source.id,
        "judgment": judge.id,
        "state_mode": "isolated",
        "allow_outputs": False,
        "cases": [
            {
                "id": name, "path": f"assets/{name}.png",
                "expectation": "must_fail" if reason else "must_pass",
                **({"preferred_fail_reason": reason} if reason else {}),
            }
            for name, reason in CONTROLS.items()
        ],
    }]
    try:
        validity = validate_graph(graph)
        if not validity["valid"]:
            raise ValueError(validity["issues"])
        graph.save(HERE / "footprint_clearance.json")
    finally:
        graph.close()


def evaluate():
    rows = []
    with ProjectSession.open(HERE / "footprint_clearance.json") as session:
        graph = session.graph
        for name in CONTROLS:
            graph.run()
            result = graph.blocks["tray_check"].last_result
            judge = graph.blocks["judge"].last_result
            if result is None or judge is None:
                raise ValueError(f"{name}: {graph.blocks['tray_check'].error}")
            judgment = judge.outputs["judgment"]
            rows.append({
                "case": name, "a1_shift_px": SHIFTS.get(name, 0),
                "passed": judgment["passed"], "fail_reasons": judgment["fail_reasons"],
                "slots": [
                    {key: slot.get(key) for key in (
                        "id", "status", "angle_error", "footprint_clearance",
                        "footprint_limiting_edge", "footprint_passed",
                    )}
                    for slot in result.outputs["report"]["slots"]
                ],
            })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Update the measured case report")
    args = parser.parse_args()
    build_project(make_registry())
    if args.report:
        result = {
            "footprint": FOOTPRINT, "minimum_clearance": MINIMUM_CLEARANCE, "cases": evaluate(),
        }
        (HERE / "footprint_evaluation.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
