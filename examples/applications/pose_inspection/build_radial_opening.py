"""Build a radial mount-hole inspection from the existing VisA board captures."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Connection, Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
CONTROL = "assets/oversized-dark-patch.png"


def prepare():
    original = json.loads((HERE / "sources.json").read_bytes())
    source = original["cases"][1]
    data = (HERE / source["image"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError("The held-out PCB photograph no longer matches the source hash")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode the held-out PCB photograph")
    center = tuple(original["control"]["filled_circle"]["center"])
    radius, color = 15, (16, 16, 16)
    cv2.circle(image, center, radius, color, thickness=-1)
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 7])
    if not ok:
        raise OSError("Could not encode the oversized patch control")
    (HERE / CONTROL).write_bytes(data.tobytes())
    provenance = {
        "source": source["image"],
        "source_sha256": source["sha256"],
        "license": "CC BY 4.0",
        "image": CONTROL,
        "sha256": hashlib.sha256(data).hexdigest(),
        "filled_circle": {"center_xy": center, "radius_px": radius, "bgr": color},
    }
    (HERE / "radial_opening_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build():
    registry = make_registry()
    graph = Graph.load(HERE / "project.json", registry)
    try:
        graph.remove("fixed")
        graph.remove("fixed_check")
        graph.blocks["source"].parameters["paths"].append(CONTROL)
        graph.blocks["source"].name = "Replay the two boards and shape controls"
        graph.blocks["credits"].description += (
            " A 15 px dark disc simulates material extending well past the nominal opening."
        )
        graph.blocks["check"].name = "Compare the area-only check"
        check = registry.create("inspect.radial_edges", block_id="radial")
        check.name = "Measure the opening rim along 48 spokes"
        check.position = [1025, 110]
        check.exposed_inputs = ["image", "pose"]
        check.exposed_outputs = ["report", "median_radius", "result_graphics"]
        graph.add(check)
        graph.blocks["verdict"].name = "Record the radial inspection judgment"
        graph.blocks["verdict"].parameters.update(fail_reason="", reason_message="")
        graph.blocks["verdict"].position = [1370, 95]
        graph.blocks["render"].name = "Draw the taught radius band and observed rims"
        graph.blocks["render"].position = [1370, 345]
        graph.blocks["filmstrip"].position = [1720, 345]
        graph.connections.remove(Connection("check", "count", "verdict", "value"))
        graph.connections.remove(Connection("check", "result_graphics", "render", "graphics_2"))
        for wire in (
            ("source", "image", check.id, "image"),
            ("board", "pose", check.id, "pose"),
            (check.id, "report", "verdict", "value"),
            (check.id, "result_graphics", "render", "graphics_2"),
        ):
            graph.connect(*wire)
        graph.example_note = ExampleNote(
            "Check for a dark opening with an in-range rim",
            "Search from the board-relative datum in 48 directions. Compare with the area-only "
            "check. A dark patch can still fill that check's region while its rim is too far out.",
        )
        validation = graph.validation_sets[0]
        validation["id"] = "pcb_radial_opening"
        validation["name"] = "PCB radial opening controls"
        validation["cases"][-1]["preferred_fail_reason"] = "radial_edge_insufficient_transitions"
        validation["cases"].append({
            "id": "oversized_dark_patch", "path": CONTROL, "expectation": "must_fail",
            "preferred_fail_reason": "radial_edge_radius_out_of_range",
        })
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "radial_opening.json")
    finally:
        graph.close()


if __name__ == "__main__":
    prepare()
    build()
