"""Rebuild the ARMBench station-health replay from the bundled source photos."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.camera_health import save_reference, train_reference
from opencv_dataflow.camera_health.model import full_region
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "Simple Plugins/reference_inspect/armbench_tote/assets"
SIZE = [612, 512]
TRAINING = "LO95CK8OLH.jpg"
CLEAR = "EZ5895NGB8.jpg"
LOADED = "P2S0835EOA.jpg"
SECOND_LOAD = "OAR1KXNIME.jpg"
CAVITY = [44, 50, 526, 340]
CASES = (
    ("empty", CLEAR, "healthy", ""),
    ("loaded", LOADED, "healthy", ""),
    ("second_load", SECOND_LOAD, "warning", ""),
    ("dimmed", "dimmed.png", "warning", ""),
    ("shifted", "shifted.png", "alarm", "camera_position_alarm"),
    ("blurred", "blurred.png", "alarm", "camera_focus_alarm"),
)
CREDIT = (
    "ARMBench Sparrow Object Segmentation, photographs by Amazon.com, Inc. (CC BY 4.0). "
    "The camera health checks use fixed rails and fasteners outside the product cavity. "
    "Three original replay exposures and three edited controls. See SOURCES.md for "
    "the original archive, hashes and transformations."
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _region(name, rectangle):
    return {"name": name, "region": {**full_region(SIZE), "rectangle": rectangle}}


def _emit_graph(reference_pin):
    registry = builtin_registry()
    graph = Graph()
    graph.bind_project_dir(HERE)

    def add(kind, block_id, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=block_id, parameters=parameters))
        block.name, block.position = name, list(position)
        return block

    try:
        graph.example_note = ExampleNote(
            "Camera health on fixed-view ARMBench tote photographs",
            "Exclude moving inventory, then compare fixture position, lighting and focus "
            "across independent photographs and controlled image changes.",
        )
        cases = []
        for case_id, name, state, reason in CASES:
            row = {
                "id": case_id,
                "path": f"assets/{name}",
                "expectation": "must_fail" if state == "alarm" else "must_pass",
            }
            if reason:
                row["preferred_fail_reason"] = reason
            cases.append(row)
        graph.validation_sets = [{
            "id": "station_health",
            "name": "Tote station health",
            "source": "source",
            "judgment": "judgment",
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": cases,
        }]
        note = add("layout.comment", "credits", "Camera health on real ARMBench photos", (0, -290))
        note.description = CREDIT
        note.node_size = "large"
        source = add(
            "input.file", "source", "Replay station photographs", (0, 0),
            source_mode="files", paths=[case["path"] for case in cases],
            repeat="stop", filename_ticket=True, path_base="project", color_format="bgr",
        )
        source.exposed_inputs = []
        source.exposed_outputs = ["image"]
        exclusion = add(
            "region.shape", "mover_area", "Exclude product cavity", (350, 260), rectangle=CAVITY,
        )
        exclusion.exposed_inputs = ["image"]
        exclusion.exposed_outputs = ["mask"]
        monitor = add(
            "inspect.camera_health", "monitor", "Measure rails and fixture", (710, 0),
            reference_path="assets/station-reference.npz", reference_sha256=reference_pin,
            auto_foreground=False,
        )
        monitor.exposed_outputs = ["report", "state", "foreground_mask", "result_graphics"]
        verdict = add(
            "inspect.final_judgment", "judgment", "Record health judgment", (1080, -225),
            mode="upstream",
        )
        verdict.exposed_inputs = ["value"]
        verdict.exposed_outputs = ["judgment"]
        overlay = add("cv.overlay_result_graphics", "overlay", "Draw region states", (1080, 150))
        overlay.exposed_inputs = ["image", "graphics_1"]
        filmstrip = add(
            "output.filmstrip_image", "filmstrip", "Show camera health in filmstrip", (1440, 150),
        )
        filmstrip.exposed_outputs = []
        for source_id, output, target, input_name in (
            ("source", "image", "mover_area", "image"),
            ("source", "image", "monitor", "image"),
            ("mover_area", "mask", "monitor", "foreground_mask"),
            ("monitor", "report", "judgment", "value"),
            ("source", "image", "overlay", "image"),
            ("monitor", "result_graphics", "overlay", "graphics_1"),
            ("overlay", "image", "filmstrip", "image"),
        ):
            graph.connect(source_id, output, target, input_name)
        graph.save(HERE / "project.json")
    finally:
        graph.close()


def build():
    assets = HERE / "assets"
    assets.mkdir(exist_ok=True)
    originals = (TRAINING, CLEAR, LOADED, SECOND_LOAD)
    for name in originals:
        copyfile(SOURCE / name, assets / name)
    training = cv2.imread(str(assets / TRAINING), cv2.IMREAD_COLOR)
    empty = cv2.imread(str(assets / CLEAR), cv2.IMREAD_COLOR)
    assert list(empty.shape[1::-1]) == SIZE
    controls = {
        "dimmed.png": np.rint(empty.astype(float) * 0.9).astype(np.uint8),
        "shifted.png": cv2.warpAffine(empty, np.float32([[1, 0, 5], [0, 1, 0]]), SIZE),
        "blurred.png": cv2.GaussianBlur(empty, (9, 9), 1.3),
    }
    for name, frame in controls.items():
        if not cv2.imwrite(str(assets / name), frame):
            raise OSError(f"Unable to write {name}")

    regions = {
        "lighting": [
            _region("Left fixture", [190, 423, 58, 30]),
            _region("Right fixture", [360, 423, 58, 30]),
        ],
        "focus": [
            _region("Upper rail", [65, 6, 455, 36]),
            _region("Mount fasteners", [80, 410, 478, 87]),
        ],
        "position": [
            _region("Upper rail", [12, 7, 588, 49]),
            _region("Fastener band", [15, 399, 576, 86]),
            _region("Left wall", [5, 80, 48, 300]),
            _region("Right wall", [563, 80, 40, 300]),
        ],
    }
    model = train_reference([training], regions)
    model.info["attribution"] = CREDIT
    pin = save_reference(model, assets / "station-reference.npz")
    _emit_graph(pin)
    provenance = {
        "dataset": "ARMBench Sparrow Object Segmentation",
        "license": "CC BY 4.0",
        "source": SOURCE.relative_to(HERE.parents[1]).as_posix(),
        "training": TRAINING,
        "original_sha256": {name: _sha(SOURCE / name) for name in originals},
        "controls_from": CLEAR,
        "transforms": {
            "dimmed.png": {"gain": 0.9, "quantization": "round to uint8"},
            "shifted.png": {"translation_px": [5, 0], "interpolation": "linear", "border": "zero"},
            "blurred.png": {"kernel": [9, 9], "sigma_px": 1.3, "border": "reflect101"},
        },
        "cavity_xywh_px": CAVITY,
        "cases": {name: state for _, name, state, _ in CASES},
        "asset_sha256": {
            name: _sha(assets / name)
            for name in sorted((*originals, *controls, "station-reference.npz"))
        },
    }
    (HERE / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    build()
