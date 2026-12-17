"""Build a controlled registration replay from a real weld photograph and its label."""

from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / "Simple Plugins/path_width/weld_bead/assets"
CAPTURE = "20230930_21h03m42s_B11_1"
REPLAY = HERE / "assets/weld_registration.png"
SHIFT = [[1, 0, -18], [0, 1, 12]]


def read_asset(path, mode):
    decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), mode)
    if decoded is None:
        raise ValueError(f"Cannot read {path}")
    return decoded


def prepare_photo():
    image = read_asset(SOURCE / f"{CAPTURE}.png", cv2.IMREAD_COLOR)
    label = read_asset(SOURCE / f"{CAPTURE}_mask.png", cv2.IMREAD_GRAYSCALE)
    if image.shape[:2] != label.shape:
        raise ValueError("The weld image and publisher label must share a pixel grid")
    ok, encoded = cv2.imencode(".png", np.dstack((image, label)))
    if not ok:
        raise ValueError("Could not encode the weld replay asset")
    REPLAY.write_bytes(encoded.tobytes())


def build_project():
    registry = make_registry()
    with closing(Graph()) as graph:
        graph.bind_project_dir(HERE)
        graph.example_note = ExampleNote(
            "Contour tolerance before and after registration of a real weld photograph",
            "Use the surrounding plate texture to recover a known camera-plane shift, then "
            "compare the weld outlines with the same 3 px tolerance.",
        )

        def add(kind, key, name, x, y, parameters=None, *, inputs=None, outputs=None):
            block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
            block.name = name
            block.position = [x, y]
            if inputs is not None:
                block.exposed_inputs = inputs
            if outputs is not None:
                block.exposed_outputs = outputs
            return block

        note = add("layout.comment", "credits", "Weld profile · Before and after ECC", 0, -300)
        note.node_size = "large"
        note.description = (
            "Weld bead images and masks, Hyun Soo Kim (2024), MIT. "
            "https://doi.org/10.6084/m9.figshare.25904014.v1. "
            "We shift one unchanged photograph and its label by (−18, +12) pixels. "
            "Only the plate background teaches ECC the correction."
        )
        add(
            "input.file", "source", "Read the weld and its annotation", 0, 130,
            {"path": REPLAY.relative_to(HERE).as_posix(), "path_base": "project",
             "color_format": "bgra"}, inputs=[], outputs=["image"],
        )
        add("cv.convert", "photo", "Extract the weld photograph", 300, 0, {"color_format": "bgr"})
        add("cv.extract_channel", "mask", "Read the publisher outline", 300, 390, {"channel": "3"})
        add(
            "region.shape", "plate", "Select textured plate below the weld", 620, -230,
            {"shape": "rectangle", "rectangle": [32, 274, 360, 126]},
            inputs=["image"], outputs=["mask", "overlay"],
        )
        for stem, label, y in [("photo", "photograph", 110), ("mask", "annotation", 580)]:
            add(
                "cv.warp_affine", f"shifted_{stem}", f"Translate the {label}", 620, y,
                {"matrix": SHIFT, "interpolation": "nearest"},
                inputs=["image"], outputs=["image"],
            )
        add(
            "inspect.align_ecc", "ecc", "Estimate translation from plate texture", 950, -75,
            {"motion": "translation", "max_iterations": 75, "min_coefficient": 0.98},
            inputs=["image", "reference", "reference_mask"],
            outputs=["image", "transform", "coefficient"],
        )
        corrected = add(
            "cv.warp_affine", "corrected", "Apply the measured shift to the annotation", 1260, 160,
            {"interpolation": "nearest"}, inputs=["image", "transform"], outputs=["image"],
        )
        corrected.input_failure_policies = {"transform": "reject_failed"}
        for key, label, x, y in [
            ("reference", "reference", 950, 355),
            ("raw", "shifted", 950, 650),
            ("aligned", "realigned", 1570, 160),
        ]:
            add(
                "inspect.contours", f"{key}_outline", f"Trace the {label} outline", x, y,
                {"expected_count": 1}, inputs=["image"], outputs=["collection"],
            )

        for key, label, y in [("raw", "Before registration", 630), ("aligned", "After ECC", 190)]:
            add(
                "inspect.contour_profile", key, f"{label} · Test the 3 px limit", 1890, y,
                {"alignment": "pixel_grid", "tolerance": 3.0},
                inputs=["reference", "sample"],
                outputs=[
                    "maximum_deviation", "rms_deviation", "violation_count", "result_graphics",
                ],
            )
            view = add(
                "cv.overlay_result_graphics", f"{key}_view", f"{label} · Show the outlines",
                2210, y, inputs=["image", "graphics_1"], outputs=["image"],
            )
            if key == "aligned":
                view.input_failure_policies = {"image": "reject_failed"}

        for source, output, target, input_ in [
            ("source", "image", "photo", "image"),
            ("source", "image", "mask", "image"),
            ("photo", "image", "plate", "image"),
            ("photo", "image", "shifted_photo", "image"),
            ("mask", "image", "shifted_mask", "image"),
            ("shifted_photo", "image", "ecc", "image"),
            ("photo", "image", "ecc", "reference"),
            ("plate", "mask", "ecc", "reference_mask"),
            ("ecc", "transform", "corrected", "transform"),
            ("shifted_mask", "image", "corrected", "image"),
            ("mask", "image", "reference_outline", "image"),
            ("shifted_mask", "image", "raw_outline", "image"),
            ("corrected", "image", "aligned_outline", "image"),
            ("reference_outline", "collection", "raw", "reference"),
            ("raw_outline", "collection", "raw", "sample"),
            ("reference_outline", "collection", "aligned", "reference"),
            ("aligned_outline", "collection", "aligned", "sample"),
            ("shifted_photo", "image", "raw_view", "image"),
            ("raw", "result_graphics", "raw_view", "graphics_1"),
            ("ecc", "image", "aligned_view", "image"),
            ("aligned", "result_graphics", "aligned_view", "graphics_1"),
        ]:
            graph.connect(source, output, target, input_)
        graph.save(HERE / "registration_replay.json")


if __name__ == "__main__":
    prepare_photo()
    build_project()
