"""Build an offline clearance-evidence replay from the attributed conveyor composite."""

import hashlib
import json

from build_example import ASSETS, HERE, add, read_image, write_png

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote
from opencv_dataflow.toolblocks import Binding, ParameterBinding

DOWNSTREAM = (406, 267, 12, 40)
UPSTREAM = (176, 111, 12, 40)
MARKER = (220, 40, 220)
PATCHES = {
    "09_downstream_unobserved": [DOWNSTREAM],
    "10_both_unobserved": [DOWNSTREAM, UPSTREAM],
}
CASES = {
    "01_downstream": None,
    "09_downstream_unobserved": None,
    "10_both_unobserved": "clearance_observation_below_minimum",
    "02_obstacle": None,
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_assets():
    source = ASSETS / "01_downstream.png"
    photo = read_image(source)
    if photo is None:
        raise ValueError("Cannot decode the conveyor composite")
    provenance = {"source_sha256": digest(source), "marker_bgr": MARKER, "controls": {}}
    for name, patches in PATCHES.items():
        image = photo.copy()
        for x, y, width, height in patches:
            image[y:y + height, x:x + width] = MARKER
        target = ASSETS / f"{name}.png"
        write_png(target, image)
        provenance["controls"][target.name] = {
            "unknown_rectangles_xywh_px": patches, "sha256": digest(target),
        }
    (HERE / "ring_observation_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build_project():
    registry = make_registry()
    graph = Graph.load(HERE / "project.json", registry)
    try:
        source, tool, judge, review = (
            graph.blocks[key] for key in ("replay", "conveyor_pick", "judge", "review")
        )
        source.name = "Replay clear, unobserved and blocked rings"
        source.parameters["paths"] = [f"assets/{name}.png" for name in CASES]
        tool.name = "Rank picks with observed clearance"
        tool.update_interface(
            {**tool.input_bindings, "observed": Binding("select", "observed")},
            tool.output_bindings, graph,
            parameter_bindings={
                **tool.parameter_bindings,
                "minimum_observed_ring_fraction":
                    ParameterBinding("select", "minimum_observed_ring_fraction"),
            },
        )
        tool.exposed_inputs = ["image", "occupancy", "observed"]
        tool.parameters["minimum_observed_ring_fraction"] = 0.97
        unknown = add(
            graph, registry, "cv.in_range", "unknown", "Find simulated missing evidence",
            (0, 275), lower=list(MARKER), upper=list(MARKER),
        )
        unknown.exposed_inputs = ["image"]
        observed = add(
            graph, registry, "cv.bitwise", "observed", "Mark observed pixels", (310, 515),
            operation="not",
        )
        observed.exposed_inputs = ["image_a"]
        graph.blocks["credits"].position = [0, 535]
        graph.blocks["credits"].description = (
            "T-LESS object 29 (Hodaň et al., CC BY 4.0) on a drawn conveyor. "
            "Purple patches simulate absent measurements; the blue patch is an obstacle."
        )
        review.name = "Show clearance evidence in the filmstrip"
        graph.connect(source.id, "image", unknown.id, "image")
        graph.connect(unknown.id, "image", observed.id, "image_a")
        graph.connect(observed.id, "image", tool.id, "observed")
        graph.example_note = ExampleNote(
            "Distinguish unknown clearance from a visible obstacle",
            "Reject a downstream candidate with insufficient observed clearance, then compare "
            "the routing to a visible obstacle and a frame with neither candidate qualified.",
        )
        graph.validation_sets = [{
            "id": "conveyor_ring_observation", "name": "Conveyor clearance evidence controls",
            "source": source.id, "judgment": judge.id, "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": name, "path": f"assets/{name}.png",
                    "expectation": "must_fail" if reason else "must_pass",
                    **({"preferred_fail_reason": reason} if reason else {}),
                }
                for name, reason in CASES.items()
            ],
        }]
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        graph.save(HERE / "ring_observation.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_assets()
    build_project()
