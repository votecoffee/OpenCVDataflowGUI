"""Build a phase-order and coverage replay using the original SOFAST images."""

import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
RECORDED = "29796e376b09c892f887982da0b4cc6fbc07839c0483357a71c01cd5cbdc22cf.json"
RECIPE = "f6aa1ae3a22ae8a59ab342d4aee195f08b2496f29a13808d91f958cccfa4784f.sdef"
BASELINE = "sofast_recorded.json"
ORDER_CONTROL = "sofast_x_phase_order.json"
COVERAGE_CONTROL = "sofast_limited_support.json"
RESTRICTED_MASK = "sofast_limited_support.png"
EXCLUDED_X = (355, 435)
CREDIT = (
    "SOFAST Landscape NSTTF mirror facet, OpenCSP Team, Sandia National Laboratories. "
    "CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/. "
    "The replay uses the measured camera codes, then changes the association of the "
    "X frames or restricts the usable test mask. See SOURCES-SOFAST.md."
)


def _pinned_file(name):
    path = ASSETS / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.stem:
        raise ValueError(f"Original SOFAST asset differs from its pin: {name}")
    return path


def _write_manifest(name, declaration):
    (ASSETS / name).write_text(
        json.dumps(declaration, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _controls():
    original_bytes = _pinned_file(RECORDED).read_bytes()
    original = json.loads(original_bytes)
    mask_path = _pinned_file(original["mask"])
    for row in original["frames"]:
        _pinned_file(row["image"])
    if [row["id"] for row in original["frames"]] != [
        "x:0", "x:1", "x:2", "x:3", "y:0", "y:1", "y:2", "y:3",
    ]:
        raise ValueError("The control requires the published four-step X/Y order")
    (ASSETS / BASELINE).write_bytes(original_bytes)

    shifted = copy.deepcopy(original)
    shifted["capture_id"] = "sofast-x-phase-order-control"
    original_x = [row["image"] for row in original["frames"][:4]]
    rotated_x = original_x[1:] + original_x[:1]
    for row, image in zip(shifted["frames"][:4], rotated_x, strict=True):
        row["image"] = image
    shifted["provenance"]["replay_control"] = (
        "Cyclically assign original X images [1,2,3,0] to declared IDs [0,1,2,3]. "
        "All image arrays and the Y assignment remain original."
    )
    _write_manifest(ORDER_CONTROL, shifted)

    restricted = copy.deepcopy(original)
    restricted["capture_id"] = "sofast-restricted-support-control"
    restricted["mask"] = RESTRICTED_MASK
    restricted["provenance"]["replay_control"] = (
        f"Exclude source-grid columns {EXCLUDED_X[0]} through {EXCLUDED_X[1] - 1} "
        "from the test mask while retaining the complete reference region."
    )
    mask = np.load(mask_path, allow_pickle=False) != 0
    mask[:, EXCLUDED_X[0] : EXCLUDED_X[1]] = False
    if not cv2.imwrite(str(ASSETS / RESTRICTED_MASK), mask.astype(np.uint8) * 255):
        raise OSError("Could not write the restricted SOFAST test mask")
    _write_manifest(COVERAGE_CONTROL, restricted)


def build():
    _controls()
    recipe = _pinned_file(RECIPE)
    graph = Graph()
    graph.bind_project_dir(HERE)
    registry = builtin_registry()

    def add(kind, block_id, title, xy, inputs=(), outputs=(), **parameters):
        block = registry.create(kind, block_id=block_id, parameters=parameters)
        block.name, block.position = title, list(xy)
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        return graph.add(block)

    try:
        graph.example_note = ExampleNote(
            "Recorded SOFAST deflectometry on a mirror facet",
            "Compare the original capture, a controlled X-frame order error, and a "
            "restricted test mask while preserving the same trained reference.",
        )
        note = add(
            "layout.comment", "credits", "SOFAST mirror facet and replay controls", (0, -285),
        )
        note.node_size = "large"
        note.description = CREDIT
        add(
            "input.simple_deflect_pair", "source", "Replay reflected-pattern captures", (0, 0),
            outputs=("capture",), source_mode="files", path_base="project", filename_ticket=True,
            repeat="stop", paths=[f"assets/{name}" for name in
                                  (BASELINE, ORDER_CONTROL, COVERAGE_CONTROL)],
        )
        inspect = add(
            "image.simple_deflectometry", "deflect", "Measure wrapped phase and coverage", (400, 0),
            inputs=("capture",),
            outputs=("report", "coverage", "count", "changed_pixels", "maps", "overlay"),
            recipe_path=f"assets/{RECIPE}", sha256=recipe.stem, source="connected capture",
        )
        inspect.node_size = "large"
        add(
            "inspect.final_judgment", "judgment", "Record phase inspection judgment", (805, -100),
            inputs=("value",), outputs=("judgment",),
        )
        add(
            "output.filmstrip_image", "filmstrip", "Show phase result in filmstrip", (805, 235),
            inputs=("image",),
        )
        for wire in (
            ("source", "capture", "deflect", "capture"),
            ("deflect", "report", "judgment", "value"),
            ("deflect", "overlay", "filmstrip", "image"),
        ):
            graph.connect(*wire)
        graph.save(HERE / "project.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build()
