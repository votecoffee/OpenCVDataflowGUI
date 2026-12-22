"""Build the original-placement and swapped-label replay from a Dynamsoft photo."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "shipping_label_barcodes" / "assets" / "IMG_8745.jpg"
SOURCE_HASH = "b3978a7bc56d42d4f24cde0261d8b9a359b2be62021cf5bbb8ffff32b0c9b8a6"
CASES = ("assets/01_as_photographed.png", "assets/02_swapped.png")
PLACEMENTS = [
    {"name": "Routing", "text": "CA 859 2-40", "rectangle": [65, 20, 920, 200]},
    {"name": "Tracking", "text": "1Z33344N5051525354", "rectangle": [65, 347, 920, 200]},
]


def build_assets():
    data = SOURCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_HASH:
        raise ValueError("Source photo differs from the reviewed example")
    source = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if source is None:
        raise ValueError("Source photo cannot be decoded")
    photo = source[505:1080, 170:1250]
    swapped = photo.copy()
    swapped[20:220], swapped[347:547] = photo[347:547], photo[20:220]
    (HERE / "assets").mkdir(exist_ok=True)
    for relative, image in zip(CASES, (photo, swapped), strict=True):
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Cannot encode {relative}")
        (HERE / relative).write_bytes(encoded.tobytes())


def build_project(graph):
    registry = make_registry()
    graph.bind_project_dir(HERE)

    def add(kind, id_, title, position, *, inputs=(), outputs=(), **parameters):
        block = graph.add(registry.create(kind, block_id=id_, parameters=parameters))
        block.name, block.position = title, list(position)
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        return block

    photo = add(
        "input.file", "replay", "Replay both label layouts", (0, 0), outputs=("image",),
        path_base="project", source_mode="files", paths=list(CASES),
    )
    reader = add(
        "inspect.read_zxing", "decode", "Read both Code 128 symbols", (325, 0),
        inputs=("image",), outputs=("codes",),
        format="Code128", draw_overlay=False, minimum_reads=0,
    )
    check = add(
        "inspect.verify_barcode_manifest", "manifest", "Check quantities and label placement",
        (650, 0), inputs=("codes",), outputs=("report", "match_fraction", "result_graphics"),
        required_counts={slot["text"]: 1 for slot in PLACEMENTS}, placements=PLACEMENTS,
    )
    judge = add(
        "inspect.final_judgment", "judge", "Record the placement verdict", (985, 0),
        inputs=("value",), outputs=("judgment",),
    )
    overlay = add(
        "cv.overlay_result_graphics", "overlay", "Mark the routing and tracking slots", (985, 250),
        inputs=("image", "graphics_1"), outputs=("image",),
    )
    filmstrip = add(
        "output.filmstrip_image", "filmstrip", "Show the label in the filmstrip", (1320, 250),
        inputs=("image",), outputs=("image",),
    )
    note = add(
        "layout.comment", "credits", "Check where each code is printed", (0, 250),
    )
    note.node_size = "large"
    note.description = (
        "Run All to compare the photographed arrangement with a deliberate swap. "
        "Both codes still decode on both tickets. Image by G (Dynamsoft), CC BY 4.0. "
        "See the example README for the dataset and exact crop."
    )

    graph.connect(photo.id, "image", reader.id, "image")
    graph.connect(reader.id, "codes", check.id, "codes")
    graph.connect(check.id, "report", judge.id, "value")
    graph.connect(check.id, "result_graphics", overlay.id, "graphics_1")
    graph.connect(photo.id, "image", overlay.id, "image")
    graph.connect(overlay.id, "image", filmstrip.id, "image")
    graph.validation_sets = [{
        "id": "barcode_placement", "name": "Barcode placement controls",
        "source": photo.id, "judgment": judge.id, "state_mode": "isolated", "allow_outputs": False,
        "cases": [
            {"id": "as_photographed", "path": CASES[0], "expectation": "must_pass"},
            {"id": "swapped", "path": CASES[1], "expectation": "must_fail",
             "preferred_fail_reason": "barcode_manifest_wrong_position"},
        ],
    }]
    result = validate_graph(graph)
    if not result["valid"]:
        raise ValueError(result["issues"])
    graph.save(HERE / "project.json")


if __name__ == "__main__":
    build_assets()
    project = Graph()
    try:
        build_project(project)
    finally:
        project.close()
