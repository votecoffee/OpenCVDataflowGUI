"""Compare focus samples with and without complete neighborhood support."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import ProjectSession, make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "focus_neighborhood.json"
CASES = {
    "01_original": None,
    "02_blurred": "camera_focus_alarm",
    "03_masked_blur": "camera_focus_alarm",
    "04_fragmented_support": "camera_focus_insufficient_neighborhood",
}
STRIPS = {"03_masked_blur": (4, 96), "04_fragmented_support": (20, 48)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_assets():
    photo = HERE / "assets/EZ5895NGB8.jpg"
    pins = json.loads((HERE / "provenance.json").read_bytes())["asset_sha256"]
    if digest(photo) != pins[photo.name]:
        raise ValueError("The photographed control source changed")
    pixels = cv2.imdecode(np.frombuffer(photo.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    blurred = cv2.GaussianBlur(pixels, (9, 9), 1.3)
    assets = HERE / "assets/focus_neighborhood"
    assets.mkdir(exist_ok=True)
    entries = {}
    for name in CASES:
        image = pixels.copy() if name == "01_original" else blurred.copy()
        foreground = np.zeros(image.shape[:2], np.uint8)
        if name in STRIPS:
            width, step = STRIPS[name]
            for left in range(100, 500, step):
                image[2:494, left:left + width] = 255
                foreground[2:494, left:left + width] = 255
        path = assets / f"{name}.png"
        packed = np.dstack((image, foreground))
        ok, encoded = cv2.imencode(".png", packed)
        if not ok:
            raise OSError(f"Cannot encode {path}")
        path.write_bytes(encoded.tobytes())
        relative = path.relative_to(HERE).as_posix()
        entries[name] = {"path": relative, "image_sha256": digest(path)}
    return entries, pins["station-reference.npz"]


def build_project(entries, pin):
    registry = make_registry()
    graph = Graph()
    graph.bind_project_dir(HERE)
    graph.example_note = ExampleNote(
        "Keep occluded neighbors out of focus measurements",
        "A known white occluder masks blur when only derivative centers are screened. "
        "Full neighborhoods recover the blur alarm or report insufficient support.",
    )

    def add(kind, block_id, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=block_id, parameters=parameters))
        block.name, block.position = title, list(position)
        return block

    source = add(
        "input.file", "source", "Replay ARMBench focus controls", (0, 80),
        source_mode="files", path_base="project", color_format="bgra",
        paths=[item["path"] for item in entries.values()],
    )
    source.exposed_outputs = ["image"]
    photo = add("cv.convert", "photo", "Original color channels", (310, -50), color_format="bgr")
    mask = add(
        "cv.extract_channel", "mask", "Extract the known obstruction mask", (310, 310), channel="3",
    )
    for block in (photo, mask):
        graph.connect(source.id, "image", block.id, "image")

    for block_id, name, y, guarded in (
        ("unrestricted", "Screen derivative centers", 270, False),
        ("guarded", "Require full focus neighborhoods", -45, True),
    ):
        monitor = add(
            "inspect.camera_health", block_id, name, (635, y),
            reference_path="assets/station-reference.npz", reference_sha256=pin,
            check_position=False, check_lighting=False, auto_foreground=False,
            focus_full_neighborhood=guarded, minimum_region_coverage=0.6,
        )
        monitor.exposed_outputs = ["report", "state", "result_graphics"]
        graph.connect(photo.id, "image", monitor.id, "image")
        graph.connect(mask.id, "image", monitor.id, "foreground_mask")

    judge = add(
        "inspect.final_judgment", "judge", "Record guarded focus verdict", (970, -90),
    )
    judge.exposed_inputs, judge.exposed_outputs = ["value"], ["judgment"]
    graph.connect("guarded", "report", judge.id, "value")
    overlay = add("cv.overlay_result_graphics", "overlay", "Show focus condition", (970, 160))
    overlay.exposed_inputs = ["image", "graphics_1"]
    graph.connect(photo.id, "image", overlay.id, "image")
    graph.connect("guarded", "result_graphics", overlay.id, "graphics_1")
    strip = add("output.filmstrip_image", "filmstrip", "Review focus results", (1300, 160))
    graph.connect(overlay.id, "image", strip.id, "image")
    credit = add("layout.comment", "credits", "ARMBench photograph", (0, -210))
    credit.node_size = "large"
    credit.description = (
        "ARMBench Sparrow Object Segmentation, Amazon.com, Inc., CC BY 4.0. "
        "Gaussian blur and masked white strips are controlled changes. See SOURCES.md."
    )
    graph.validation_sets = [{
        "id": "focus_neighborhood_controls",
        "name": "Focus neighborhood controls", "source": source.id, "judgment": judge.id,
        "state_mode": "isolated", "allow_outputs": False,
        "cases": [
            {"id": name, **entries[name], "expectation": "must_fail" if reason else "must_pass",
             **({"preferred_fail_reason": reason} if reason else {})}
            for name, reason in CASES.items()
        ],
    }]
    try:
        validity = validate_graph(graph)
        if not validity["valid"]:
            raise ValueError(validity["issues"])
        graph.save(PROJECT)
    finally:
        graph.close()


def read_focus_report(block):
    if block.last_result is None:
        raise ValueError(block.error)
    result = block.last_result.outputs["report"]
    fields = ("name", "state", "value", "reason", "coverage", "focus_support_coverage")
    return {"state": result["state"], "regions": [
        {key: row[key] for key in fields if key in row} for row in result["checks"]
    ]}


def evaluate():
    rows = {}
    with ProjectSession.open(PROJECT) as session:
        graph = session.graph
        for name in CASES:
            graph.run()
            rows[name] = {
                mode: read_focus_report(graph.blocks[mode]) for mode in ("unrestricted", "guarded")
            }
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Refresh the measured focus report")
    args = parser.parse_args()
    assets, pin = build_assets()
    build_project(assets, pin)
    if args.report:
        data = {"reference_sha256": pin, "assets": assets, "measurements": evaluate()}
        (HERE / "focus_neighborhood_evaluation.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
