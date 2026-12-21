"""Build the VOC-inspired label evaluation projects from bundled VisA inputs."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1]
SOURCE = EXAMPLES / "assets/visa-pcb2-normal-0621.jpg"
PREVIOUS = EXAMPLES / "Simple Plugins/pixel_segmentation/pcb_laminate"
CASES = (
    ("project.json", 15, "Review pixel agreement for a permissive laminate threshold."),
    ("tight_threshold.json", 90, "Find the labeled laminate lost by a tighter threshold."),
)


def read(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_assets():
    label_path = PREVIOUS / "validation-labels.png"
    derivative_path = PREVIOUS / "pcb-0621-blue-excess.png"
    original = read(label_path)
    photo = cv2.resize(read(SOURCE), original.shape[::-1], interpolation=cv2.INTER_AREA)
    blue = cv2.subtract(photo[:, :, 0], photo[:, :, 2])
    np.testing.assert_array_equal(blue, read(derivative_path))
    if not np.isin(original, [0, 1, 2]).all():
        raise ValueError("Existing VisA labels need the original ignore/background/laminate IDs")
    labels = np.asarray([255, 0, 1], np.uint8)[original]
    assets = HERE / "assets"
    assets.mkdir(exist_ok=True)
    for name, pixels in (("pcb.png", photo), ("blue_excess.png", blue), ("reference.png", labels)):
        ok, data = cv2.imencode(".png", pixels)
        if not ok:
            raise RuntimeError(f"Could not encode {name}")
        (assets / name).write_bytes(data.tobytes())
    truth = {}
    for name, threshold, _ in CASES:
        truth[name] = [
            [int(np.count_nonzero((labels == row) & ((blue > threshold) == bool(column))))
             for column in (0, 1)]
            for row in (0, 1)
        ]
    evidence = {
        "photo_sha256": sha(SOURCE),
        "published_annotation_sha256": sha(label_path),
        "published_blue_excess_sha256": sha(derivative_path),
        "remap": {"0": 255, "1": 0, "2": 1},
        "expected_confusion_without_unknown": truth,
        "assets_sha256": {name: sha(assets / name)
                          for name in ("pcb.png", "blue_excess.png", "reference.png")},
    }
    (HERE / "provenance.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build(filename, threshold, purpose):
    graph = Graph()
    graph.bind_project_dir(HERE)
    graph.example_note = ExampleNote("Semantic pixel evaluation on a VisA PCB", purpose)
    registry = builtin_registry()

    def add(kind, key, title, xy, *, inputs=(), outputs=(), **parameters):
        block = registry.create(kind, block_id=key, parameters=parameters)
        block.name, block.position = title, list(xy)
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        graph.add(block)
        return block

    try:
        note = add("layout.comment", "source_note", "VisA PCB and sparse labels", (0, -190))
        note.node_size = "large"
        note.description = (
            "VisA PCB2 normal 0621, Zou et al., CC BY 4.0. "
            "Existing Dataflow PCB laminate annotations mark scored pixels. "
            "Unmarked pixels use void ID 255. " + purpose
        )
        add("input.file", "photo", "VisA PCB photograph", (0, 35),
            outputs=("image", "ticket"), path="assets/pcb.png", path_base="project",
            color_format="bgr", filename_ticket=True)
        for key, title, y in (
            ("blue_excess", "Blue minus red image", 215),
            ("reference", "Sparse reference labels", 390),
        ):
            block = add("input.file", key, title, (355, y), inputs=("ticket",), outputs=("image",),
                        path=f"assets/{key}.png", path_base="project", color_format="gray")
            block.ticket_settings["mode"] = "external"
            graph.connect("photo", "ticket", key, "ticket")
        add("cv.threshold", "candidate", "Predict laminate with a threshold", (710, 100),
            inputs=("image",), outputs=("image",), value=threshold, max_value=1)
        add("ml.evaluate_segmentation", "evaluation", "Score annotated pixels", (1050, 200),
            inputs=("reference", "prediction", "image"), outputs=("mean_iou", "errors", "report"),
            alignment="pixel_grid", class_names=["Background", "Laminate"], minimum_mean_iou=0.95)
        add("inspect.final_judgment", "judgment", "Record semantic judgment", (1410, 200),
            inputs=("value",), outputs=("judgment",))
        for wire in (
            ("blue_excess", "image", "candidate", "image"),
            ("candidate", "image", "evaluation", "prediction"),
            ("reference", "image", "evaluation", "reference"),
            ("photo", "image", "evaluation", "image"),
            ("evaluation", "report", "judgment", "value"),
        ):
            graph.connect(*wire)
        graph.save(HERE / filename)
    finally:
        graph.close()


if __name__ == "__main__":
    write_assets()
    for case in CASES:
        build(*case)
