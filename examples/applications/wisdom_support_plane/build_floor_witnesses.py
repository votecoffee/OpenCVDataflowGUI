"""Build a pooled-versus-independent floor witness inspection from WISDOM frame 140."""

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
WITNESSES = ((350, 137, 195, 80), (458, 73, 24, 20))
ADDED_DEPTH_CODES = 240
CASES = {
    "depth.png": None,
    "witness_displaced_depth.png": "plane_witness_bias",
    "witness_missing_depth.png": "plane_witness_insufficient_coverage",
}


def prepare():
    base = json.loads((HERE / "provenance.json").read_bytes())
    pngs = base["cropped_png_sha256"]

    def read(name):
        raw = (ASSETS / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != pngs[name]:
            raise ValueError(f"Unexpected WISDOM source asset: {name}")
        return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)

    depth, fit, validation = (
        read(name) for name in ("depth.png", "fit.png", "validation_labels.png")
    )
    labels = np.zeros(depth.shape, np.uint8)
    for label, (x, y, w, h) in enumerate(WITNESSES, 1):
        labels[y:y + h, x:x + w] = label
    selected = labels != 0
    if (
        np.any(selected & ((validation != 0) | (fit != 0) | (depth == 0)))
        or np.count_nonzero(labels == 2) != 480
    ):
        raise ValueError("Both prepared witnesses must be independent, visible floor")
    displaced, missing = depth.copy(), depth.copy()
    displaced[labels == 2] += ADDED_DEPTH_CODES
    missing[labels == 2] = 0

    derivatives = {}
    for name, pixels in (
        ("witness_labels.png", labels),
        ("witness_displaced_depth.png", displaced),
        ("witness_missing_depth.png", missing),
    ):
        ok, png = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise OSError(f"Could not encode {name}")
        data = png.tobytes()
        (ASSETS / name).write_bytes(data)
        derivatives[name] = hashlib.sha256(data).hexdigest()

    provenance = {
        "dataset": base["dataset"],
        "source_license": base["license"],
        "frame": base["frame"],
        "base_images_sha256": {name: pngs[name] for name in ("depth.png", "fit.png",
                                                           "validation_labels.png")},
        "witnesses_xywh": WITNESSES,
        "witnesses_pixels": [int(np.count_nonzero(labels == id_)) for id_ in (1, 2)],
        "edited_witness_id": 2,
        "displaced_depth_codes_added": ADDED_DEPTH_CODES,
        "displaced_axial_mm": ADDED_DEPTH_CODES * base["depth_m_per_code"] * 1000,
        "missing_depth_code": 0,
        "png_sha256": derivatives,
    }
    (HERE / "floor_witness_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return base["depth_m_per_code"]


def build(step):
    registry = make_registry()
    graph = Graph.load(HERE / "project.json", registry)

    def add(kind, id_, title, xy, *, inputs=(), outputs=(), **parameters):
        node = registry.create(kind, block_id=id_, parameters=parameters)
        node.name, node.position = title, list(xy)
        node.exposed_inputs, node.exposed_outputs = list(inputs), list(outputs)
        return graph.add(node)

    try:
        keep = {"credit", "depth", "fit", "camera", "plane"}
        for id_ in list(graph.blocks):
            if id_ not in keep:
                graph.remove(id_)
        depth = graph.blocks["depth"]
        depth.name = "Replay WISDOM depth and local controls"
        depth.parameters.update(
            path="", paths=[f"assets/{name}" for name in CASES], source_mode="files", repeat="stop",
        )
        graph.blocks["plane"].exposed_outputs = ["signed_distance_m", "valid_mask", "report"]
        graph.blocks["plane"].preview_output = "signed_distance_m"
        graph.blocks["credit"].description += (
            " Hold the fitting pixels constant and assess two smaller independent floor "
            "witnesses. The controls edit only witness 2."
        )
        graph.example_note = ExampleNote(
            "Qualify independent WISDOM floor witnesses",
            "Compare one pooled mask with two labeled witnesses against the same fitted plane. "
            "Small local changes can pass the pooled check and fail the independent limits.",
        )
        labels = add(
            "input.file", "witnesses", "Load taught witness labels", (335, -205),
            inputs=("ticket",), outputs=("image",),
            path="assets/witness_labels.png", path_base="project", color_format="gray",
        )
        labels.ticket_settings["mode"] = "external"
        add(
            "cv.compare_pixels", "merge_witnesses", "Pool both witnesses as one label", (690, -215),
            inputs=("image_a",), outputs=("mask",), operation="greater", scalar=0,
        )
        for key, name, y in (
            ("pooled", "Check both witnesses pooled", -215),
            ("independent", "Check each floor witness", 45),
        ):
            add(
                "3d.verify_plane_witnesses", key, name, (1030, y),
                inputs=("residual", "witnesses", "valid_mask"),
                outputs=("report", "unobserved_mask", "result_graphics"),
                alignment="pixel_grid",
            )
            graph.connect("plane", "signed_distance_m", key, "residual")
            graph.connect("plane", "valid_mask", key, "valid_mask")
        add(
            "3d.normalize_depth", "preview", "Prepare metric depth preview", (690, 400),
            inputs=("samples",), outputs=("depth",), meters_per_code=step, display_max_m=1.6,
        )
        judge = add(
            "inspect.final_judgment", "judge", "Record independent witness judgment", (1385, 40),
            inputs=("value",), outputs=("judgment",),
        )
        add(
            "cv.overlay_result_graphics", "review", "Review each witness on depth", (1385, 300),
            inputs=("image", "graphics_1"), outputs=("image",),
        )
        add(
            "output.filmstrip_image", "filmstrip", "Display floor-witness results", (1720, 300),
            inputs=("image",), outputs=("image",),
        )
        for wire in (
            ("depth", "ticket", "witnesses", "ticket"),
            ("witnesses", "image", "merge_witnesses", "image_a"),
            ("witnesses", "image", "independent", "witnesses"),
            ("merge_witnesses", "mask", "pooled", "witnesses"),
            ("independent", "report", judge.id, "value"),
            ("independent", "result_graphics", "review", "graphics_1"),
            ("depth", "image", "preview", "samples"),
            ("preview", "depth", "review", "image"),
            ("review", "image", "filmstrip", "image"),
        ):
            graph.connect(*wire)
        graph.validation_sets = [{
            "id": "independent_floor_witnesses", "name": "Independent floor witness controls",
            "source": depth.id, "judgment": judge.id, "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {"id": Path(name).stem, "path": f"assets/{name}",
                 "expectation": "must_fail" if reason else "must_pass",
                 **({"preferred_fail_reason": reason} if reason else {})}
                for name, reason in CASES.items()
            ],
        }]
        validation = validate_graph(graph)
        if not validation["valid"]:
            raise ValueError(validation["issues"])
        graph.save(HERE / "floor_witnesses.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build(prepare())
