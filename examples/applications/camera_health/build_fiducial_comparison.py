"""Compare camera-position references on the tote frame and inside the tote."""

import hashlib
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from build_example import HERE, TRAINING, _region

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.camera_health import save_reference, train_reference
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

CASES = ("EZ5895NGB8.jpg", "P2S0835EOA.jpg", "OAR1KXNIME.jpg", "shifted.png")
STATIONS = {
    "fixture": (
        "Track exterior fixture fasteners",
        (("Left fixture fastener", [26, 413, 31, 28]),
         ("Right fixture fastener", [555, 408, 32, 28])),
    ),
    "floor": (
        "Track landmarks inside the tote",
        (("Upper left floor hole", [140, 124, 27, 27]),
         ("Lower right floor hole", [380, 270, 28, 27])),
    ),
}
CREDIT = (
    "ARMBench Sparrow Object Segmentation, photographs by Amazon.com, Inc. (CC BY 4.0). "
    "Both position monitors use the same reference photo and thresholds. One places its "
    "landmarks outside the inventory area. The other places them on the tote floor. "
    "The final ticket verdict and filmstrip are from the exterior fixture branch."
)


def train_models():
    raw = (HERE / "assets" / TRAINING).read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read {TRAINING}")
    models = {}
    for key, (_, markers) in STATIONS.items():
        regions = {"fiducials": [_region(name, rect) for name, rect in markers]}
        model = train_reference([image], regions)
        model.info["attribution"] = CREDIT
        model.info["training_image"] = TRAINING
        model.info["training_image_sha256"] = hashlib.sha256(raw).hexdigest()
        path = HERE / "assets" / f"fiducials-{key}.npz"
        pin = save_reference(model, path)
        models[key] = (path.relative_to(HERE).as_posix(), pin)
    return models


def build():
    models = train_models()
    registry = builtin_registry()
    with closing(Graph()) as graph:
        graph.bind_project_dir(HERE)
        graph.example_note = ExampleNote(
            "Compare exterior and tote-floor fiducials on real ARMBench photographs",
            "See floor landmarks lose support under incoming inventory while fixed fasteners "
            "stay visible. Verify that both positions register a known camera shift.",
        )

        def add(kind, key, name, x, y, **parameters):
            block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
            block.name, block.position = name, [x, y]
            return block

        note = add("layout.comment", "credits", "Choose where to teach fiducials", 0, -300)
        note.description, note.node_size = CREDIT, "large"
        source = add(
            "input.file", "source", "Replay empty, loaded and shifted totes", 0, 80,
            source_mode="files", paths=[f"assets/{name}" for name in CASES],
            repeat="stop", filename_ticket=True, path_base="project", color_format="bgr",
        )
        source.exposed_inputs, source.exposed_outputs = [], ["image"]
        for key, y in (("fixture", 0), ("floor", 345)):
            path, pin = models[key]
            monitor = add(
                "inspect.camera_health", key, STATIONS[key][0], 355, y,
                reference_path=path, reference_sha256=pin, position_method="fiducials",
                check_lighting=False, check_focus=False, auto_foreground=False,
                fiducial_search_margin=18,
            )
            monitor.exposed_inputs = ["image"]
            monitor.exposed_outputs = ["state", "report", "transform", "result_graphics"]
            graph.connect(source.id, "image", monitor.id, "image")
            view = add(
                "cv.overlay_result_graphics", f"{key}_view", f"{key.title()} landmarks · Overlay",
                725, y,
            )
            view.exposed_inputs = ["image", "graphics_1"]
            graph.connect(source.id, "image", view.id, "image")
            graph.connect(monitor.id, "result_graphics", view.id, "graphics_1")
        final = add(
            "inspect.final_judgment", "judgment", "Record the exterior fixture verdict",
            725, -270, mode="upstream",
        )
        final.exposed_inputs, final.exposed_outputs = ["value"], ["judgment"]
        graph.connect("fixture", "report", final.id, "value")
        review = add(
            "output.filmstrip_image", "filmstrip", "Show exterior fiducials in filmstrip", 1100, 0,
        )
        review.exposed_outputs = []
        graph.connect("fixture_view", "image", review.id, "image")
        graph.validation_sets = [{
            "id": "fixture_fiducials",
            "name": "Exterior fiducial controls",
            "source": source.id,
            "judgment": final.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {"id": Path(name).stem, "path": f"assets/{name}", "expectation": "must_pass"}
                for name in CASES[:-1]
            ] + [{
                "id": "shifted", "path": f"assets/{CASES[-1]}", "expectation": "must_fail",
                "preferred_fail_reason": "camera_position_alarm",
            }],
        }]
        graph.save(HERE / "fiducial_placement.json")


if __name__ == "__main__":
    build()
