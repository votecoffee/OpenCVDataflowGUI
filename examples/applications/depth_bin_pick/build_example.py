"""Build the ticket-coordinated bin picking recipe and WISDOM frame 113 controls."""

import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "Simple Plugins" / "bin_picking" / "wisdom_clutter" / "assets"
ASSETS = HERE / "assets"
DEPTH = "frame113_depth.png"
IMAGE = "frame113_color.png"
RECIPE = "frame113.sbp"
LABEL_CASES = ("frame113_labels.png", "frame113_target8.png", "frame113_no_targets.png")
RECIPE_SHA256 = "b773af5df9ef6183f15e198221780776e3d438b3c249071a07af8fe06e5797d8"
FAIL_REASON = "No geometrically eligible suction alternative"


def build_assets():
    ASSETS.mkdir(exist_ok=True)
    if hashlib.sha256((SOURCE / RECIPE).read_bytes()).hexdigest() != RECIPE_SHA256:
        raise ValueError("WISDOM recipe differs from the reviewed capture recipe")
    for name in (DEPTH, IMAGE, RECIPE, *LABEL_CASES[:2]):
        shutil.copyfile(SOURCE / name, ASSETS / name)
    labels = cv2.imdecode(np.frombuffer((ASSETS / LABEL_CASES[0]).read_bytes(), np.uint8), -1)
    ok, encoded = cv2.imencode(".png", np.zeros_like(labels))
    if not ok:
        raise ValueError("Could not encode the empty target map")
    (ASSETS / LABEL_CASES[2]).write_bytes(encoded.tobytes())


def add(graph, registry, kind, id_, name, position, **parameters):
    block = graph.add(registry.create(kind, block_id=id_, parameters=parameters))
    block.name, block.position = name, list(position)
    return block


def build_pick_tool(registry, *, configured):
    graph = Graph()
    join = add(
        graph,
        registry,
        "flow.join",
        "join",
        "Wait for matching capture tickets",
        (0, 70),
        branches=3,
        max_pending=8,
        max_bytes_mb=32.0,
    )
    branches = ("branch_1", "branch_2", "branch_3")
    join.exposed_inputs = list(branches)
    join.exposed_outputs = [*branches, "queued"]
    picker = add(
        graph,
        registry,
        "3d.simple_bin_picking",
        "plan",
        "Plan suction contacts",
        (335, 70),
        recipe_path=f"assets/{RECIPE}" if configured else "",
        sha256=RECIPE_SHA256 if configured else "",
        ranking="height",
    )
    inputs = ("depth", "instances", "image")
    for wire, name in zip(branches, inputs, strict=True):
        graph.connect(join.id, wire, picker.id, name)
    tool = ToolBlock(
        graph,
        {name: Binding(join.id, wire) for name, wire in zip(inputs, branches, strict=True)},
        {
            **{
                name: Binding(picker.id, name)
                for name in ("picks", "count", "report", "overlay", "graphics", "tcp", "pregrasp")
            },
            "queued": Binding(join.id, "queued"),
        },
        parameter_bindings={
            name: ParameterBinding(picker.id, name)
            for name in ("ranking", "sampling", "render_graphics")
        }
        if configured
        else {},
        block_id="pick",
    )
    tool.name = "Review depth-assisted bin picks"
    tool.description = (
        "Plan suction contacts only after depth, target labels and color share a ticket."
    )
    tool.position = [640, 95]
    tool.preview_output = "graphics"
    return tool


def image_source(graph, registry, id_, name, position, **parameters):
    return add(
        graph,
        registry,
        "input.file",
        id_,
        name,
        position,
        path_base="project",
        color_format="unchanged",
        pixel_depth="unchanged",
        **parameters,
    )


def build_project(registry):
    graph = Graph()
    graph.bind_project_dir(HERE)
    labels = image_source(
        graph,
        registry,
        "targets",
        "Replay the three target maps",
        (0, 70),
        source_mode="files",
        paths=[f"assets/{name}" for name in LABEL_CASES],
    )
    labels.exposed_inputs, labels.exposed_outputs = [], ["image", "ticket"]
    depth = image_source(
        graph,
        registry,
        "depth",
        "Read measured axial depth",
        (310, 210),
        path=f"assets/{DEPTH}",
    )
    color = image_source(
        graph,
        registry,
        "color",
        "Read registered color",
        (310, 365),
        path=f"assets/{IMAGE}",
    )
    for source in (depth, color):
        source.exposed_inputs, source.exposed_outputs = ["ticket"], ["image"]
        source.ticket_settings["mode"] = "external"
        graph.connect(labels.id, "ticket", source.id, "ticket")
    tool = graph.add(build_pick_tool(registry, configured=True))
    graph.connect(depth.id, "image", tool.id, "depth")
    graph.connect(labels.id, "image", tool.id, "instances")
    graph.connect(color.id, "image", tool.id, "image")
    final = add(
        graph,
        registry,
        "inspect.final_judgment",
        "decision",
        "Final contact decision",
        (990, 70),
    )
    final.exposed_inputs, final.exposed_outputs = ["value"], ["judgment"]
    graph.connect(tool.id, "report", final.id, "value")
    review = add(
        graph,
        registry,
        "output.filmstrip_image",
        "review",
        "Show the camera overlay",
        (990, 235),
    )
    graph.connect(tool.id, "overlay", review.id, "image")
    note = add(
        graph, registry, "layout.comment", "source_credits", "WISDOM real frame 113", (0, 310)
    )
    note.description = (
        "Recorded color, depth and visible labels from WISDOM-Real (UC Berkeley, CC BY 4.0). "
        "Run All to compare all visible parts, obstructed instance 8, and an empty target map. "
        "See SOURCES.md for the source and depth units."
    )
    note.node_size = "large"
    graph.validation_sets = [
        {
            "id": "depth_pick_controls",
            "name": "Depth-assisted contact controls",
            "source": labels.id,
            "judgment": final.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": name.removesuffix(".png"),
                    "path": f"assets/{name}",
                    "image_sha256": hashlib.sha256((ASSETS / name).read_bytes()).hexdigest(),
                    "expectation": "must_fail" if i else "must_pass",
                    **({"preferred_fail_reason": FAIL_REASON} if i else {}),
                }
                for i, name in enumerate(LABEL_CASES)
            ],
        }
    ]
    graph.save(HERE / "depth_bin_pick.json")


def main():
    build_assets()
    registry = make_registry()
    build_project(registry)
    (HERE / "toolblocks").mkdir(exist_ok=True)
    build_pick_tool(registry, configured=False).export(
        HERE / "toolblocks" / "depth_bin_pick.toolblock.json"
    )


if __name__ == "__main__":
    main()
