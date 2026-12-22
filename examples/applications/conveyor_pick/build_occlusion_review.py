"""Build and evaluate the conveyor replay for masked part occlusion."""

import argparse
import json
from pathlib import Path

from build_example import ASSETS, HERE, pick_toolblock, read_image, write_png

from opencv_dataflow.assistant_api import ProjectSession, make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote
from opencv_dataflow.payloads import NO_VALUE

BASELINE = HERE / "project.json"
GUIDED = HERE / "occlusion_review.json"
CASES = {
    "01_downstream": None,
    "07_downstream_occluded": None,
    "08_both_occluded": "footprint_occluded",
    "02_obstacle": None,
}
PATCHES = {
    "07_downstream_occluded": [(344, 288)],
    "08_both_occluded": [(344, 288), (119, 132)],
}


def build_graph(registry):
    clear = read_image(ASSETS / "01_downstream.png")
    for case, positions in PATCHES.items():
        canvas = clear.copy()
        for x, y in positions:
            canvas[y:y + 12, x:x + 14] = (235, 45, 35)
        write_png(ASSETS / f"{case}.png", canvas)
    graph = Graph.load(BASELINE, registry)
    try:
        graph.remove("conveyor_pick")
        tool = graph.add(pick_toolblock(registry, read_image(ASSETS / "reference.png"),
                                       with_occlusion=True))
        tool.name = "Select a pick with ring clearance and visible surface"
        tool.parameters.update(require_occlusion_mask=True, maximum_occluded_fraction=0.02)
        graph.blocks["replay"].parameters["paths"] = [f"assets/{case}.png" for case in CASES]
        graph.blocks["replay"].name = "Replay clear, covered and adjacent-obstacle views"
        graph.blocks["obstacles"].name = "Mask labeled blue obstructions"
        graph.blocks["credits"].description = (
            "T-LESS object 29, Hodaň et al., CC BY 4.0. Blue rectangles simulate "
            "visible obstructions in the composite. Review the ring and footprint scores."
        )
        graph.blocks["review"].name = "Show rejected footprints and selected pick"
        graph.connect("replay", "image", tool.id, "image")
        graph.connect("obstacles", "image", tool.id, "occupancy")
        graph.connect("obstacles", "image", tool.id, "occlusion")
        graph.connect(tool.id, "candidates", "judge", "value")
        graph.connect(tool.id, "overlay", "review", "image")
        graph.example_note = ExampleNote(
            "Check for a covered conveyor pick",
            "Compare a clear part, covered footprints and an obstruction in the clearance ring.",
        )
        graph.validation_sets = [{
            "id": "conveyor_occlusion_controls",
            "name": "Conveyor occlusion controls",
            "source": "replay",
            "judgment": "judge",
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": case, "path": f"assets/{case}.png",
                    "expectation": "must_fail" if reason else "must_pass",
                    **({"preferred_fail_reason": reason} if reason else {}),
                }
                for case, reason in CASES.items()
            ],
        }]
        validity = validate_graph(graph)
        if not validity["valid"]:
            raise ValueError(validity["issues"])
        graph.save(GUIDED)
    finally:
        graph.close()


def evaluate(graph_path: Path):
    rows = []
    with ProjectSession.open(graph_path) as session:
        graph = session.graph
        graph.blocks["replay"].parameters["paths"] = [f"assets/{case}.png" for case in CASES]
        block = graph.blocks["conveyor_pick"]
        for case in CASES:
            graph.run()
            result = block.last_result
            if result is None:
                raise ValueError(block.error)
            pick = result.outputs["pose"]
            candidates = result.outputs["candidates"]
            rows.append({
                "case": case,
                "picked_origin": None if pick is NO_VALUE else pick["origin"],
                "candidates": [
                    {
                        "origin": item["pose"]["origin"], "score": round(item["score"], 6),
                        **{key: item.get(key) for key in (
                            "occupied_pixels", "footprint_pixels", "occluded_pixels",
                            "occluded_fraction", "reasons",
                        )},
                    }
                    for item in candidates
                ],
            })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Refresh the occlusion report")
    args = parser.parse_args()
    build_graph(make_registry())
    if args.report:
        data = {"ring_only": evaluate(BASELINE), "occlusion_check": evaluate(GUIDED)}
        (HERE / "occlusion_evaluation.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
