"""Build photographed tracking-label cases and a reusable comparison ToolBlock."""

import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
PHOTOS = HERE.parent / "shipping_label_barcodes" / "assets"
OCR_DATA = HERE.parents[1] / "Optional packages" / "Tesseract" / "assets" / "tessdata"
ENGLISH_SHA256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
PHOTO_PINS = {
    "IMG_8745.jpg": "b3978a7bc56d42d4f24cde0261d8b9a359b2be62021cf5bbb8ffff32b0c9b8a6",
    "IMG_8747.jpg": "072a67fbebce3d0bf9e8d2f77434e0a3134fe196b14f123c3a195d2694a6ee2f",
    "IMG_9568.jpg": "8418fbf45a87d87661cc5ca1ebf32783156afcf4fb73f9dfd42dcaf7259206ac",
    "IMG_9591.jpg": "ae3ee4d63aebb574cc74611f1c1a998979bfc6475f2888ba9a431e09b7b7b08f",
}
CONTROLS = {
    "IMG_8745.jpg": None,
    "IMG_8747.jpg": None,
    "IMG_9568.jpg": None,
    "IMG_9591.jpg": None,
    "printed_mismatch.png": "label_text_mismatch",
    "missing_print.png": "label_print_missing",
    "missing_barcode.png": "label_code_missing",
}


def checked_copy(path, target, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected bytes in {path.name}")
    shutil.copyfile(path, target)


def write_png(name, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode {name}")
    (ASSETS / name).write_bytes(data.tobytes())


def build_assets():
    (ASSETS / "tessdata").mkdir(parents=True, exist_ok=True)
    checked_copy(OCR_DATA / "eng.traineddata", ASSETS / "tessdata/eng.traineddata", ENGLISH_SHA256)
    shutil.copyfile(OCR_DATA / "LICENSE-APACHE-2.0.txt", ASSETS / "tessdata/LICENSE-APACHE-2.0.txt")
    for name, digest in PHOTO_PINS.items():
        checked_copy(PHOTOS / name, ASSETS / name, digest)
    data = (ASSETS / "IMG_8745.jpg").read_bytes()
    original = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    blank = original.copy()
    blank[1047:1079, 489:831] = 244
    write_png("missing_print.png", blank[470:1160, 190:1180])
    mismatch = blank.copy()
    cv2.putText(
        mismatch,
        "1Z 333 44N 50 5152 5359",
        (518, 1067),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.59,
        (18, 18, 18),
        1,
        cv2.LINE_AA,
    )
    write_png("printed_mismatch.png", mismatch[470:1160, 190:1180])
    missing = original.copy()
    missing[866:1047, 260:1069] = 244
    write_png("missing_barcode.png", missing[470:1160, 190:1180])


def add(graph, registry, kind, id_, title, position, **parameters):
    block = graph.add(registry.create(kind, block_id=id_, parameters=parameters))
    block.name, block.position = title, list(position)
    return block


def build_toolblock(registry):
    graph = Graph()
    route = add(
        graph,
        registry,
        "flow.split",
        "route",
        "Share camera image",
        (0, 95),
        branches=3,
    )
    route.exposed_outputs = ["branch_1", "branch_2", "branch_3"]
    reader = add(
        graph,
        registry,
        "inspect.read_zxing",
        "reader",
        "Decode Code 128 symbols",
        (315, -30),
        format="Code128",
        draw_overlay=False,
    )
    reader.exposed_inputs, reader.exposed_outputs = ["image"], ["codes", "count"]
    locate = add(
        graph,
        registry,
        "inspect.crop_code128_text",
        "crop",
        "Straighten the printed line",
        (625, 150),
        target_prefix="1Z",
    )
    locate.exposed_outputs = ["image", "regions", "selected", "result_graphics"]
    threshold = add(
        graph,
        registry,
        "cv.threshold",
        "threshold",
        "Separate print from paper",
        (940, 135),
        value=200.0,
    )
    threshold.exposed_inputs, threshold.exposed_outputs = ["image"], ["image"]
    ocr = add(
        graph,
        registry,
        "cv.tesseract_ocr",
        "ocr",
        "Read the printed tracking number",
        (1255, 10),
        tessdata_path="assets/tessdata",
        language_sha256={"eng": ENGLISH_SHA256},
        layout="line",
        minimum_confidence=1,
        padding=12,
    )
    ocr.exposed_inputs = ["image", "regions"]
    ocr.exposed_outputs = ["text", "words", "report", "result_graphics"]
    compare = add(
        graph,
        registry,
        "inspect.verify_printed_code",
        "compare",
        "Compare the two reads",
        (1585, 25),
    )
    render = add(
        graph,
        registry,
        "cv.overlay_result_graphics",
        "overlay",
        "Mark text on the original label",
        (1585, 265),
    )
    for source, output, target, input_ in (
        (route, "branch_1", reader, "image"),
        (route, "branch_2", locate, "image"),
        (route, "branch_3", render, "image"),
        (reader, "codes", locate, "codes"),
        (locate, "image", threshold, "image"),
        (threshold, "image", ocr, "image"),
        (locate, "regions", ocr, "regions"),
        (locate, "selected", compare, "codes"),
        (ocr, "text", compare, "text"),
        (locate, "result_graphics", render, "graphics_1"),
        (ocr, "result_graphics", render, "graphics_2"),
    ):
        graph.connect(source.id, output, target.id, input_)
    block = ToolBlock(
        graph,
        {"image": Binding(route.id, "value")},
        {
            "report": Binding(compare.id, "report"),
            "matched": Binding(compare.id, "matched"),
            "barcode": Binding(locate.id, "selected"),
            "words": Binding(ocr.id, "words"),
            "overlay": Binding(render.id, "image"),
        },
        parameter_bindings={
            "barcode_prefix": ParameterBinding(locate.id, "target_prefix"),
            "printed_field": ParameterBinding(locate.id, "relative_rect"),
            "normalization": ParameterBinding(compare.id, "normalization"),
            "printed_threshold": ParameterBinding(threshold.id, "value"),
            "minimum_ocr_confidence": ParameterBinding(ocr.id, "minimum_confidence"),
        },
        block_id="label_check",
    )
    block.name = "Verify printed tracking number"
    block.description = (
        "Find the printed field from the Code 128 geometry, then compare independent reads."
    )
    block.position = [330, 35]
    block.preview_output = "overlay"
    return block


def main():
    build_assets()
    graph, registry = Graph(), make_registry()
    graph.bind_project_dir(HERE)
    camera = add(
        graph,
        registry,
        "input.file",
        "replay",
        "Recorded tracking labels",
        (0, 35),
        path_base="project",
        source_mode="files",
        paths=[f"assets/{name}" for name in CONTROLS],
    )
    camera.exposed_outputs = ["image"]
    tool = graph.add(build_toolblock(registry))
    judge = add(
        graph,
        registry,
        "inspect.final_judgment",
        "judge",
        "Final label judgment",
        (675, 35),
    )
    judge.exposed_inputs, judge.exposed_outputs = ["value"], ["judgment"]
    review = add(
        graph,
        registry,
        "output.filmstrip_image",
        "review",
        "Show label and OCR boxes",
        (675, 220),
    )
    note = add(
        graph, registry, "layout.comment", "credits", "Dynamsoft label photographs", (0, 285)
    )
    note.description = (
        "UPS Synthetic Shipping Label Dataset, creator G (Dynamsoft), CC BY 4.0. "
        "The four captures and three edited controls are described in SOURCES.md."
    )
    note.node_size = "large"
    graph.connect(camera.id, "image", tool.id, "image")
    graph.connect(tool.id, "report", judge.id, "value")
    graph.connect(tool.id, "overlay", review.id, "image")
    graph.validation_sets = [
        {
            "id": "tracking_label_controls",
            "name": "Printed tracking label controls",
            "source": camera.id,
            "judgment": judge.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": Path(name).stem,
                    "path": f"assets/{name}",
                    "expectation": "must_fail" if reason else "must_pass",
                    **({"preferred_fail_reason": reason} if reason else {}),
                }
                for name, reason in CONTROLS.items()
            ],
        }
    ]
    graph.save(HERE / "label_text_verification.json")
    (HERE / "toolblocks").mkdir(exist_ok=True)
    tool.export(HERE / "toolblocks/label_text_verification.toolblock.json")


if __name__ == "__main__":
    main()
