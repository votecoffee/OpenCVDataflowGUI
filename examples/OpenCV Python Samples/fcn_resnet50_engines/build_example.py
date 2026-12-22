"""Build the FCN engine comparison and record its decoded labels."""

import hashlib
import json

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote
from opencv_dataflow.model_contracts import configuration, image_preprocessing, revision

from prepare_model import FOLDER, MODEL_BYTES, MODEL_PATH, MODEL_SHA256, MODEL_URL, checked_model

ASSETS = FOLDER / "assets"
PHOTO_SHA256 = "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
    "cat", "chair", "cow", "dining table", "dog", "horse", "motorbike", "person",
    "potted plant", "sheep", "sofa", "train", "tv monitor",
]
ENGINES = ("new", "classic")
SIDE = 384
PERSON = 15
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def model_contract(block, engine):
    data = {
        "model": "onnx_inference_contract_v1", "schema_version": 1,
        "block_type": block.type_id, "configuration": configuration(block),
        "preprocessing": {"": image_preprocessing(block.parameters)},
        "artifact": {"file": "model.onnx", "bytes": MODEL_BYTES, "sha256": MODEL_SHA256},
    }
    write_json(MODEL_PATH.parent / f"{engine}.json", {**data, "revision": revision(data)})


def build(live):
    graph = Graph()
    graph.bind_project_dir(FOLDER)
    graph.set_branch_workers(1)
    purpose = (
        "Run the same published FCN model on OpenCV’s New and Classic CPU engines."
        if live else
        "Review saved labels from both OpenCV FCN runs and inspect engine agreement."
    )
    graph.example_note = ExampleNote("Compare FCN-ResNet50 engine outputs", purpose)
    registry = builtin_registry()

    def add(kind, key, title, xy, *, pins=(), outs=(), description="", **parameters):
        block = registry.create(kind, block_id=key, parameters=parameters)
        block.name, block.position = title, list(xy)
        block.description = description
        block.exposed_inputs, block.exposed_outputs = list(pins), list(outs)
        graph.add(block)
        return block

    try:
        note = add(
            "layout.comment", "credit", "Purpose and data credit", (0, -255),
            description=purpose + " Photograph: NASA, Eileen Collins (public domain). "
            "Model: ONNX Model Zoo FCN-ResNet50. See this example’s README for sources.",
        )
        note.node_size = "large"
        add(
            "input.file", "photo", "NASA astronaut photograph", (0, 40),
            outs=("image", "ticket"), color_format="bgr", path_base="project",
            path="assets/astronaut.png", filename_ticket=True,
        )
        label_pins = {}
        for engine, y in zip(ENGINES, (40, 350), strict=True):
            if live:
                infer = add(
                    "ml.dnn", engine, f"{engine.title()} CPU inference", (340, y),
                    pins=("image",), outs=("tensors", "preprocessing", "receipt"),
                    contract_path=f"assets/model/{engine}.json", width=SIDE, height=SIDE,
                    color_format="rgb", mean=[value * 255 for value in MEAN], std=STD,
                    output_names=["out"], engine=engine, max_output_elements=SIDE * SIDE * 21,
                )
                model_contract(infer, engine)
                key = f"{engine}_labels"
                add(
                    "ml.decode_segmentation", key, f"{engine.title()} source-grid labels", (675, y),
                    pins=("image", "tensors", "preprocessing"), outs=("labels", "mask", "report"),
                    output_name="out", class_count=21, labels=CLASSES, selected_class_ids=[PERSON],
                )
                for wire in (
                    ("photo", "image", engine, "image"), ("photo", "image", key, "image"),
                    (engine, "tensors", key, "tensors"),
                    (engine, "preprocessing", key, "preprocessing"),
                ):
                    graph.connect(*wire)
                label_pins[engine] = (key, "labels")
            else:
                labels = add(
                    "input.file", engine, f"Recorded {engine.title()} labels", (345, y),
                    pins=("ticket",), outs=("image",), path=f"assets/{engine}_labels.png",
                    path_base="project", color_format="gray",
                )
                labels.ticket_settings["mode"] = "external"
                graph.connect("photo", "ticket", engine, "ticket")
                label_pins[engine] = (engine, "image")
        report_x = 1015 if live else 685
        add(
            "ml.evaluate_segmentation", "agreement", "Compare the two engine outputs", (report_x, 140),
            pins=("reference", "prediction"), outs=("mean_iou", "errors", "report"),
            class_names=CLASSES, alignment="same_frame" if live else "pixel_grid",
            include_background=True, minimum_mean_iou=1.0,
            description="The Classic result serves as the comparison reference for this photograph.",
        )
        graph.connect(*label_pins["new"], "agreement", "prediction")
        graph.connect(*label_pins["classic"], "agreement", "reference")
        if live:
            mask = ("new_labels", "mask")
            cutout_x = report_x
        else:
            add(
                "cv.compare_pixels", "person", "Select person class 15", (report_x, -145),
                pins=("image_a",), outs=("mask", "count"), operation="equal", scalar=PERSON,
            )
            graph.connect(*label_pins["new"], "person", "image_a")
            mask = ("person", "mask")
            cutout_x = report_x + 325
        add(
            "cv.apply_mask", "cutout", "Show the selected silhouette", (cutout_x, -370),
            pins=("image", "mask"), outs=("image",),
        )
        graph.connect("photo", "image", "cutout", "image")
        graph.connect(*mask, "cutout", "mask")
        add(
            "output.filmstrip_image", "filmstrip", "Show cutout in results", (cutout_x + 330, -370),
            pins=("image",), outs=("image",),
        )
        graph.connect("cutout", "image", "filmstrip", "image")
        graph.save(FOLDER / ("run_inference.json" if live else "project.json"))
    finally:
        graph.close()


def capture():
    checked_model(MODEL_PATH)
    photo = ASSETS / "astronaut.png"
    if hashlib.sha256(photo.read_bytes()).hexdigest() != PHOTO_SHA256:
        raise ValueError("Unexpected NASA photograph bytes")
    graph = Graph.load(FOLDER / "run_inference.json", builtin_registry())
    try:
        graph.set_run_profile("lean")
        graph.run()
        emitted = {key: block.last_result for key, block in graph.blocks.items()
                   if not block.layout_only}
        if any(result is None or not result.passed for result in emitted.values()):
            errors = {key: block.error for key, block in graph.blocks.items() if block.error}
            raise ValueError(f"FCN inference project did not pass: {errors}")
        masks = {}
        images = {}
        for engine in ENGINES:
            labels = emitted[f"{engine}_labels"].outputs["labels"]
            if labels.min() < 0 or labels.max() >= len(CLASSES):
                raise ValueError("Unexpected label IDs")
            ok, png = cv2.imencode(".png", np.asarray(labels, np.uint8))
            if not ok:
                raise ValueError("Unable to encode source-grid labels")
            data = png.tobytes()
            (ASSETS / f"{engine}_labels.png").write_bytes(data)
            masks[engine] = hashlib.sha256(data).hexdigest()
            images[engine] = labels
        agreement = emitted["agreement"].outputs["report"]
        write_json(
            FOLDER / "provenance.json",
            {
                "opencv_version": cv2.__version__, "model_source": MODEL_URL,
                "model_sha256": MODEL_SHA256, "photo_sha256": PHOTO_SHA256,
                "input_size": [SIDE, SIDE], "label_size": [512, 512],
                "out_shape": [1, 21, SIDE, SIDE], "label_png_sha256": masks,
                "compared_pixels": agreement["scored_pixels"],
                "differing_labels": int(np.count_nonzero(images["new"] != images["classic"])),
                "person_pixels": int(np.count_nonzero(images["new"] == PERSON)),
                "mean_iou": agreement["mean_iou"],
            },
        )
    finally:
        graph.close()


if __name__ == "__main__":
    build(live=True)
    capture()
    build(live=False)
