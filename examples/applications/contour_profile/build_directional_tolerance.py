"""Build an asymmetric contour inspection using a real weld photograph and label."""

import hashlib
import json
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = "assets/weld_registration.png"
SOURCE_SHA256 = "71ce269b7e5f9398eec1b77a9dacb52621b869615bd7cbf6cbdb9c04154587bc"
CASES = (
    (SOURCE, 0, None),
    ("assets/weld_excess_8px.png", 8, None),
    ("assets/weld_missing_8px.png", -8, "contour_profile_missing_material"),
    ("assets/weld_excess_14px.png", 14, "contour_profile_excess_material"),
)


def build_controls():
    original = (HERE / SOURCE).read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise ValueError("The attributed weld photograph and publisher mask changed")
    image = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (448, 448, 4):
        raise ValueError("The weld PNG must contain the photograph and annotation alpha")
    if not np.all(image[230, 200:224, 3] == 255) or np.any(image[231, 200:224, 3]):
        raise ValueError("The selected lower weld boundary differs from the taught flat segment")
    contours, _ = cv2.findContours(image[..., 3], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        raise ValueError("The taught mask must contain exactly one outer weld outline")
    reference = contours[0].reshape(-1, 2).tolist()
    hashes, edits = {SOURCE: SOURCE_SHA256}, []
    for asset, shift, _ in CASES[1:]:
        edited = image.copy()
        top, bottom = sorted((231, 231 + shift))
        fill = 255 if shift > 0 else 0
        edited[top:bottom, 200:224, 3] = fill
        ok, encoded = cv2.imencode(".png", edited, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise OSError(f"Cannot encode {asset}")
        (HERE / asset).write_bytes(encoded)
        hashes[asset] = hashlib.sha256(encoded).hexdigest()
        edits.append({
            "file": asset, "sha256": hashes[asset], "alpha_fill": fill,
            "rectangle_xywh": [200, top, 24, bottom - top], "lower_boundary_offset_px": shift,
        })
    (HERE / "directional_tolerance_provenance.json").write_text(
        json.dumps({
            "publisher": "Hyun Soo Kim (2024), Weld bead images and masks",
            "source_dataset": "https://doi.org/10.6084/m9.figshare.25904014.v1",
            "source_capture": "20230930_21h03m42s_B11_1",
            "license": "MIT", "packed_source": SOURCE, "packed_source_sha256": SOURCE_SHA256,
            "edits": edits,
        }, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return hashes, reference


def build_project(hashes, reference):
    registry = make_registry()
    with closing(Graph()) as graph:
        graph.bind_project_dir(HERE)
        recipe = graph.recipes.put("B11_1 outline", {"reference_outline": reference})
        graph.recipes.activate(recipe, project_default=True)

        def add(kind, key, name, position, *, inputs=None, outputs=None, **parameters):
            block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
            block.name, block.position = name, position
            if inputs is not None:
                block.exposed_inputs = inputs
            if outputs is not None:
                block.exposed_outputs = outputs
            return block

        graph.example_note = ExampleNote(
            "Judge a weld outline with separate limits for missing and excess material",
            "The photograph stays fixed while annotation controls shift a short edge segment. "
            "Eight pixels of excess pass, eight pixels of missing material fail.",
        )
        note = add("layout.comment", "credit", "Weld photo and publisher outline", [0, 420])
        note.node_size = "large"
        note.description = (
            "Hyun Soo Kim (2024), Weld bead images and masks, MIT. The replay uses B11_1 "
            "and modifies only the publisher annotation for three controlled comparisons."
        )
        add(
            "recipe.field", "reference", "Read the taught weld outline", [615, 15],
            path="settings.reference_outline", inputs=["value"], outputs=["value"],
        )
        add(
            "input.file", "source", "Replay the weld and edited outlines", [0, 225],
            path_base="project", color_format="bgra", source_mode="files",
            paths=[name for name, *_ in CASES], outputs=["image"],
        )
        add("cv.extract_channel", "sample_mask", "Read the sample annotation", [310, 225],
            channel="3")
        add("inspect.contours", "sample_outline", "Trace the sample boundary", [615, 225],
            expected_count=1, inputs=["image"], outputs=["collection"])
        add("cv.convert", "photo", "Show the unchanged photograph", [310, 450], color_format="bgr")
        add(
            "inspect.contour_profile", "directional", "Limit missing to 4 px and excess to 10 px",
            [925, 30], alignment="pixel_grid", tolerance_mode="directional", maximum_missing=4,
            maximum_excess=10, outputs=["report", "maximum_deviation", "result_graphics"],
        )
        add(
            "inspect.contour_profile", "symmetric", "Compare a common 10 px limit", [925, 245],
            alignment="pixel_grid", tolerance=10, outputs=["report", "maximum_deviation"],
        )
        add("inspect.final_judgment", "judge", "Record the directional verdict", [1240, 30])
        add(
            "cv.overlay_result_graphics", "review", "Draw directional violations on the photo",
            [1240, 450], inputs=["image", "graphics_1"],
        )
        add("output.filmstrip_image", "filmstrip", "Show the weld verdict", [1540, 450])

        for target in ("directional", "symmetric"):
            graph.connect("reference", "value", target, "reference")
            graph.connect("sample_outline", "collection", target, "sample")
        for wire in (
            ("source", "image", "reference", "value"),
            ("source", "image", "sample_mask", "image"),
            ("sample_mask", "image", "sample_outline", "image"),
            ("source", "image", "photo", "image"),
            ("directional", "report", "judge", "value"),
            ("directional", "result_graphics", "review", "graphics_1"),
            ("photo", "image", "review", "image"),
            ("review", "image", "filmstrip", "image"),
        ):
            graph.connect(*wire)

        graph.validation_sets = [{
            "id": "weld_directional_tolerance", "name": "Weld directional tolerance",
            "source": "source", "judgment": "judge", "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": Path(name).stem, "path": name, "image_sha256": hashes[name],
                    "expectation": "must_fail" if reason else "must_pass",
                    **({"preferred_fail_reason": reason} if reason else {}),
                }
                for name, _, reason in CASES
            ],
        }]
        verdict = validate_graph(graph)
        if not verdict["valid"]:
            raise ValueError(verdict["issues"])
        graph.save(HERE / "directional_tolerance.json")


if __name__ == "__main__":
    build_project(*build_controls())
