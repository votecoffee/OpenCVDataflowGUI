"""Build a localized surface-loss inspection from a licensed VisA PCB photograph."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
SOURCE = HERE.parents[1] / "assets/showcase/visa-pcb2-0000.png"
SOURCE_SHA256 = "f0bde89a9c4adc33c69d601e00f1ad4bd2de5d4b224c0f62c13cbe26875aa196"
CASE_REASON = {
    SOURCE.name: None,
    "shift_right_2px.png": None,
    "scattered_loss.png": None,
    "corner_chip.png": "mask_missing_component_above_limit",
    "interior_void.png": "mask_missing_component_above_limit",
    "extra_tab.png": "mask_extra_component_above_limit",
}
LOWER, UPPER = [90, 80, 40], [125, 255, 255]
KERNEL = 7
REFERENCE = "taught_foreground.png"
BACKGROUND = (88, 88, 88)
CORNER = [[77, 91], [114, 94], [79, 127]]
VOID = [[132, 154], [153, 174]]
TAB = [[61, 147], [81, 171]]
SCATTER = [
    [[126, 135], [138, 149]], [[180, 132], [192, 146]],
    [[240, 147], [252, 161]], [[279, 155], [291, 169]],
]


def build_assets():
    original = SOURCE.read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected VisA prepared source hash")
    image = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode the source PCB photo")
    ASSETS.mkdir(exist_ok=True)
    (ASSETS / SOURCE.name).write_bytes(original)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    reference = cv2.morphologyEx(
        cv2.inRange(hsv, np.array(LOWER), np.array(UPPER)), cv2.MORPH_CLOSE,
        np.ones((KERNEL, KERNEL), np.uint8),
    )
    shifted = cv2.warpAffine(
        image, np.float32([[1, 0, 2], [0, 1, 0]]), image.shape[1::-1],
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE,
    )
    chip, void, tab, scatter = (image.copy() for _ in range(4))
    cv2.fillPoly(chip, [np.int32(CORNER)], BACKGROUND)
    cv2.rectangle(void, *map(tuple, VOID), BACKGROUND, -1)
    tab_color = tuple(map(int, np.median(image[reference != 0], axis=0)))
    cv2.rectangle(tab, *map(tuple, TAB), tab_color, -1)
    for bounds in SCATTER:
        cv2.rectangle(scatter, *map(tuple, bounds), BACKGROUND, -1)

    for name, pixels in (
        (REFERENCE, reference), ("shift_right_2px.png", shifted),
        ("scattered_loss.png", scatter), ("corner_chip.png", chip),
        ("interior_void.png", void), ("extra_tab.png", tab),
    ):
        ok, encoded = cv2.imencode(".png", pixels)
        if not ok:
            raise OSError(f"Could not encode {name}")
        (ASSETS / name).write_bytes(encoded.tobytes())

    provenance = {
        "dataset": "VisA PCB2 normal photo 0000",
        "source_license": "CC BY 4.0",
        "prepared_source_path": "examples/assets/showcase/visa-pcb2-0000.png",
        "prepared_source_sha256": SOURCE_SHA256,
        "rectangles_include_both_endpoints": True,
        "controls": {
            "shift_right_2px.png": {"translation_px": [2, 0]},
            "corner_chip.png": {"polygon": CORNER, "fill_bgr": BACKGROUND},
            "interior_void.png": {"rectangle": VOID, "fill_bgr": BACKGROUND},
            "scattered_loss.png": {"rectangles": SCATTER, "fill_bgr": BACKGROUND},
            "extra_tab.png": {"rectangle": TAB, "fill_bgr": tab_color},
            REFERENCE: {"hsv_lower": LOWER, "hsv_upper": UPPER, "closing_kernel_px": KERNEL},
        },
        "sha256": {
            name: hashlib.sha256((ASSETS / name).read_bytes()).hexdigest()
            for name in (*CASE_REASON, REFERENCE)
        },
    }
    (ASSETS / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build_project():
    registry = make_registry()
    graph = Graph()
    graph.bind_project_dir(HERE)

    def add(type_id, id_, name, position, *, inputs=(), outputs=(), **params):
        block = registry.create(type_id, block_id=id_, parameters=params)
        block.name = name
        block.position = list(position)
        block.exposed_inputs = list(inputs)
        block.exposed_outputs = list(outputs)
        return graph.add(block)

    try:
        paths = [f"assets/{name}" for name in CASE_REASON]
        source = add(
            "input.file", "photo", "Replay the PCB photograph and controls", (0, 0),
            outputs=("image", "ticket"), source_mode="files", paths=paths,
            path_base="project", filename_ticket=True, color_format="bgr",
        )
        reference = add(
            "input.file", "reference", "Load taught foreground mask", (690, -270),
            inputs=("ticket",), outputs=("image",), path=f"assets/{REFERENCE}",
            path_base="project", color_format="gray",
        )
        reference.ticket_settings["mode"] = "external"
        add(
            "cv.convert", "hsv", "Convert to HSV", (325, 0),
            inputs=("image",), outputs=("image",), color_format="hsv",
        )
        add(
            "cv.in_range", "color", "Segment blue foreground", (660, 0),
            inputs=("image",), outputs=("image",), lower=LOWER, upper=UPPER,
        )
        add(
            "cv.morphology", "mask", "Close small segmentation breaks", (990, 0),
            inputs=("image",), outputs=("image",), kernel=KERNEL, shape="rect", operation="close",
        )
        comparison = add(
            "inspect.mask_boundary", "compare", "Check total and connected defect areas",
            (1330, 0), inputs=("reference", "sample", "image"),
            outputs=("measurements", "missing_beyond_tolerance", "extra_beyond_tolerance",
                     "result_graphics"),
            alignment="pixel_grid", tickets="require_match", tolerance=3.0,
            check_boundary=False, check_area=True, maximum_missing_pixels=800,
            maximum_extra_pixels=800, maximum_missing_component_pixels=120,
            maximum_extra_component_pixels=120,
        )
        judge = add(
            "inspect.final_judgment", "judge", "Record PCB inspection judgment", (1700, 0),
            inputs=("value",), outputs=("judgment",),
        )
        add(
            "cv.overlay_result_graphics", "overlay", "Review defects on the photograph",
            (1700, 220),
            inputs=("image", "graphics_1"), outputs=("image",),
        )
        add(
            "output.filmstrip_image", "filmstrip", "Show defect outlines in the filmstrip",
            (2040, 220),
            inputs=("image",), outputs=("image",),
        )
        note = add("layout.comment", "credit", "VisA PCB2 photograph and controls", (0, -270))
        note.node_size = "large"
        note.description = (
            "PCB2 normal 0000 by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and "
            "Onkar Dabeer, ECCV 2022, CC BY 4.0. https://registry.opendata.aws/visa/ "
            "The recipe uses the prepared photograph and controlled pixel edits. See README.md."
        )
        graph.example_note = ExampleNote(
            "Connected PCB mask defects on a real photograph",
            "Run all six tickets to compare normal and shifted captures, scattered losses, "
            "a corner chip, an interior void, and extra foreground. A three-pixel tolerance "
            "absorbs small boundary motion. Large connected patches fail the inspection.",
        )
        for wire in (
            ("photo", "ticket", "reference", "ticket"),
            ("photo", "image", "hsv", "image"),
            ("hsv", "image", "color", "image"),
            ("color", "image", "mask", "image"),
            ("mask", "image", comparison.id, "sample"),
            ("reference", "image", comparison.id, "reference"),
            ("photo", "image", comparison.id, "image"),
            (comparison.id, "measurements", judge.id, "value"),
            ("photo", "image", "overlay", "image"),
            (comparison.id, "result_graphics", "overlay", "graphics_1"),
            ("overlay", "image", "filmstrip", "image"),
        ):
            graph.connect(*wire)
        graph.validation_sets = [{
            "id": "pcb_local_defects", "name": "PCB local area controls",
            "source": source.id, "judgment": judge.id, "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": Path(name).stem, "path": f"assets/{name}",
                    "expectation": "must_fail" if reason else "must_pass",
                    **({"preferred_fail_reason": reason} if reason else {}),
                }
                for name, reason in CASE_REASON.items()
            ],
        }]
        validation = validate_graph(graph)
        if not validation["valid"]:
            raise ValueError(validation["issues"])
        graph.save(HERE / "project.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_assets()
    build_project()
