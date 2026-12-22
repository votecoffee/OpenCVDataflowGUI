"""Build two exact-payload inspections from a pinned published Data Matrix photograph."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "datamatrix_reading"
PHOTO = "IMG20260320082339.jpg"
SELECTED = {"case-111": 1, "case-117": 1, "case-184": 1}
REVISION = "12ab5aa7cc0f9070242c5c9f707d1b54f618bc80"


def inputs():
    annotations = json.loads((SOURCE / "photo_annotations.json").read_bytes())
    if annotations["source_revision"] != REVISION:
        raise ValueError("Unexpected Data Matrix source revision")
    case = next(row for row in annotations["cases"] if row["file"] == PHOTO)
    expected = dict(sorted(Counter(row["text"] for row in case["annotations"]).items()))
    if sum(expected.values()) != 56 or not SELECTED.keys() <= expected.keys():
        raise ValueError("Expected all 56 annotated labels on the original sheet")
    original = (SOURCE / "assets" / PHOTO).read_bytes()
    if hashlib.sha256(original).hexdigest() != case["sha256"]:
        raise ValueError("Prepared photo no longer matches the source hash")
    (HERE / "assets").mkdir(exist_ok=True)
    (HERE / "assets" / PHOTO).write_bytes(original)
    provenance = {
        "dataset": "Dynamsoft Skewed Data Matrix",
        "license": annotations["license"],
        "source_revision": REVISION,
        "original_annotations_sha256": annotations["original_annotations_sha256"],
        "prepared_photo": PHOTO,
        "prepared_photo_sha256": case["sha256"],
        "selected_manifest": SELECTED,
        "annotated_manifest": expected,
    }
    (HERE / "assets/provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return expected


def build(registry, filename, expected, *, full_sheet):
    graph = Graph()
    graph.bind_project_dir(HERE)

    def add(type_id, id_, name, xy, *, inputs=(), outputs=(), **params):
        block = registry.create(type_id, block_id=id_, parameters=params)
        block.name, block.position = name, list(xy)
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        return graph.add(block)

    try:
        if full_sheet:
            subject = "Reconcile the full annotated Data Matrix sheet"
            purpose = "Tiled reads still miss required payloads and include an unlisted read."
        else:
            subject = "Check three required payloads on a photographed sheet"
            purpose = (
                "Whole-frame reading misses case-117. The tiled reader recovers it and "
                "supplies the recorded verdict."
            )
        graph.example_note = ExampleNote(subject, purpose)
        note = add("layout.comment", "credits", "Dynamsoft photographed sheet", (0, -240))
        note.node_size = "large"
        note.description = (
            "Dynamsoft Corporation, Skewed Data Matrix, CC BY 4.0. The original prepared "
            "photograph and annotation-derived counts are pinned in assets/provenance.json. "
            "See the README for license and source links."
        )
        photo = add(
            "input.file", "photo", "Load the photographed sheet", (0, 0),
            outputs=("image",), path=f"assets/{PHOTO}", path_base="project",
            filename_ticket=True, color_format="bgr",
        )
        modes = ("tiled",) if full_sheet else ("whole", "tiled")
        for index, mode in enumerate(modes):
            tiled = mode == "tiled"
            y = index * 250
            reader = add(
                "inspect.read_zxing", mode, "Scan with overlapping tiles" if tiled else "Scan once",
                (330, y), inputs=("image",), outputs=("codes", "count"),
                format="DataMatrix", text_mode="Plain", draw_overlay=False,
                minimum_reads=0, tile_rows=4 if tiled else 1, tile_columns=4 if tiled else 1,
                tile_margin=128,
            )
            manifest = add(
                "inspect.verify_barcode_manifest", f"{mode}_manifest",
                "Verify tiled payloads" if tiled else "Verify whole-frame payloads", (675, y),
                inputs=("codes",), outputs=("report", "match_fraction", "result_graphics"),
                required_counts=expected, unlisted="reject" if full_sheet else "allow",
            )
            graph.connect(photo.id, "image", reader.id, "image")
            graph.connect(reader.id, "codes", manifest.id, "codes")

        judge = add(
            "inspect.final_judgment", "judge", "Record the tiled verdict", (1020, 0),
            inputs=("value",), outputs=("judgment",),
        )
        review = add(
            "cv.overlay_result_graphics", "overlay", "Outline verified and unexpected labels",
            (1020, 250), inputs=("image", "graphics_1"), outputs=("image",),
        )
        filmstrip = add(
            "output.filmstrip_image", "filmstrip", "Show the tiled review", (1370, 250),
            inputs=("image",), outputs=("image",),
        )
        graph.connect("tiled_manifest", "report", judge.id, "value")
        graph.connect(photo.id, "image", review.id, "image")
        graph.connect("tiled_manifest", "result_graphics", review.id, "graphics_1")
        graph.connect(review.id, "image", filmstrip.id, "image")
        control = {
            "id": "photographed_sheet", "path": f"assets/{PHOTO}",
            "expectation": "must_fail" if full_sheet else "must_pass",
        }
        if full_sheet:
            control["preferred_fail_reason"] = "barcode_manifest_missing"
        graph.validation_sets = [{
            "id": "manifest_control",
            "name": "Full sheet manifest" if full_sheet else "Selected manifest",
            "source": photo.id, "judgment": judge.id, "state_mode": "isolated",
            "allow_outputs": False, "cases": [control],
        }]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / filename)
    finally:
        graph.close()


if __name__ == "__main__":
    expected = inputs()
    registry = make_registry()
    build(registry, "project.json", SELECTED, full_sheet=False)
    build(registry, "full_sheet.json", expected, full_sheet=True)
