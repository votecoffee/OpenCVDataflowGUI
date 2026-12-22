"""Build reference-patch PCB controls from the existing VisA material-color case."""

import argparse
import hashlib
import json

import cv2
import numpy as np
from build_example import HERE, PINS, add, make_toolblock

from opencv_dataflow.alpha_composition import linear_to_srgb, srgb_to_linear
from opencv_dataflow.assistant_api import ProjectSession, make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

ANCHORS = [
    ("Upper right witness", [371, 76, 18, 14]),
    ("Upper left witness", [173, 76, 18, 14]),
    ("Right center witness", [341, 154, 18, 14]),
]
CAST_BGR = [0.62, 0.90, 0.95]
CONTROLS = {
    "cast_board": ("visa-pcb2-0621.png", None),
    "cast_wrong_material": ("wrong_solder_mask.png", "color_zone_delta_e"),
    "cast_glare": ("glare_lower_mask.png", "color_zone_insufficient_pixels"),
}
HOLDS = {
    "anchor_clipped": ("visa-pcb2-0621.png", "color_anchor_coverage"),
    "anchor_shadow": ("visa-pcb2-0621.png", "color_anchor_disagreement"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_photo(name):
    file = HERE / "assets" / name
    if name in PINS and digest(file) != PINS[name]:
        raise ValueError(f"Unexpected source photo {name}")
    image = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {file}")
    return image


def to_u8(linear):
    return np.rint(linear_to_srgb(np.clip(linear, 0, 1)) * 255).astype(np.uint8)


def teach_patches():
    rgb = read_photo("visa-pcb2-0000.png")[..., ::-1] / 255.0
    specs = []
    for name, rect in ANCHORS:
        x, y, w, h = rect
        pixels = rgb[y:y + h, x:x + w]
        usable = ((pixels > 0.02) & (pixels < 0.98)).all(axis=-1)
        median = np.median(srgb_to_linear(pixels[usable]), axis=0)
        specs.append({"name": name, "rectangle": rect, "linear_rgb": median.tolist()})
    return specs


def build_assets():
    (HERE / "anchor_assets").mkdir(exist_ok=True)
    provenance = []
    for case, (filename, _) in {**CONTROLS, **HOLDS}.items():
        rgb = read_photo(filename)
        cast = srgb_to_linear(rgb / 255.0) * CAST_BGR
        x, y, w, h = ANCHORS[0][1]
        if case == "anchor_shadow":
            cast[y:y + h, x:x + w] *= 0.67
        result = to_u8(cast)
        if case == "cast_glare":
            result[204:217, 125:144] = 255  # Keep the documented lower-zone glare clipped.
        elif case == "anchor_clipped":
            result[y:y + h, x:x + w] = 255
        output = HERE / "anchor_assets" / f"{case}.png"
        ok, encoded = cv2.imencode(".png", result)
        if not ok:
            raise OSError(f"Cannot encode {output}")
        output.write_bytes(encoded.tobytes())
        provenance.append({
            "file": output.relative_to(HERE).as_posix(),
            "sha256": digest(output), "source": f"assets/{filename}",
            "source_sha256": digest(HERE / "assets" / filename),
        })
    return provenance


def build_project(registry, *, holds):
    graph = Graph()
    graph.bind_project_dir(HERE)
    cases = HOLDS if holds else CONTROLS
    graph.example_note = ExampleNote(
        "Reference patch holds" if holds else "Correct color cast before material inspection",
        "Review rejected illumination witnesses." if holds else
        "Normalize color from witness patches and check three taught material zones.",
    )
    source = add(
        graph, registry, "input.file", "replay", "Replay real PCB photos with controlled changes",
        (0, 100), path_base="project", source_mode="files",
        paths=[f"anchor_assets/{name}.png" for name in cases],
    )
    source.exposed_outputs = ["image"]
    balance = add(
        graph, registry, "calibration.reference_patch_balance", "balance",
        "Check reference patches", (320, 100), patches=teach_patches(), maximum_gain=3.2,
    )
    balance.exposed_inputs = ["image"]
    balance.exposed_outputs = ["image", "valid_mask", "report", "result_graphics"]
    judge = add(
        graph, registry, "inspect.final_judgment", "judge", "Record the final ticket judgment",
        (965, 40),
    )
    review = add(
        graph, registry, "output.filmstrip_image", "review", "Show the inspected zones",
        (965, 235),
    )
    note = add(
        graph, registry, "layout.comment", "credit", "VisA PCB2 photographs", (0, 335),
    )
    note.node_size = "large"
    note.description = (
        "VisA PCB2, Zou et al. (ECCV 2022), CC BY 4.0. All inputs derive from the "
        "separately captured PCB. The changes are documented beside the project."
    )
    graph.connect(source.id, "image", balance.id, "image")
    if holds:
        overlay = add(
            graph, registry, "cv.overlay_result_graphics", "overlay", "Mark the reference patches",
            (640, 235),
        )
        review.name = "Show reference holds"
        graph.connect(source.id, "image", overlay.id, "image")
        graph.connect(balance.id, "result_graphics", overlay.id, "graphics_1")
        graph.connect(overlay.id, "image", review.id, "image")
        graph.connect(balance.id, "report", judge.id, "value")
        filename, validation = "reference_patch_holds.json", "reference_patch_holds"
    else:
        check = graph.add(make_toolblock(registry))
        check.position = [640, 100]
        graph.connect(balance.id, "image", check.id, "image")
        graph.connect(balance.id, "valid_mask", check.id, "mask")
        graph.connect(check.id, "report", judge.id, "value")
        graph.connect(check.id, "overlay", review.id, "image")
        filename, validation = "reference_patch_balance.json", "reference_patch_material_check"
    graph.validation_sets = [{
        "id": validation,
        "name": "Reference patch holds" if holds else "Reference patch material check",
        "source": source.id,
        "judgment": judge.id,
        "state_mode": "isolated",
        "allow_outputs": False,
        "cases": [
            {
                "id": name,
                "path": f"anchor_assets/{name}.png",
                "expectation": "must_fail" if reason else "must_pass",
                **({"preferred_fail_reason": reason} if reason else {}),
            }
            for name, (_, reason) in cases.items()
        ],
    }]
    try:
        validity = validate_graph(graph)
        if not validity["valid"]:
            raise ValueError(validity["issues"])
        graph.save(HERE / filename)
    finally:
        graph.close()


def color_rows(report):
    return [{
        "zone": row["name"], "delta_e00": row["delta_e"], "usable_fraction": row["usable_fraction"],
    } for row in report["zones"]]


def replay(registry):
    direct = make_toolblock(registry)
    try:
        with ProjectSession.open(HERE / "reference_patch_balance.json", registry) as session:
            graph = session.graph
            rows = []
            for name in CONTROLS:
                graph.run()
                photo = graph.blocks["replay"].last_result.outputs["image"]
                before = direct.execute({"image": photo})
                after = graph.blocks["material_check"].last_result
                balance = graph.blocks["balance"].last_result
                judgment = graph.blocks["judge"].last_result.outputs["judgment"]
                rows.append({
                    "case": name, "raw_passed": before.passed, "corrected_passed": after.passed,
                    "raw_zones": color_rows(before.outputs["report"]),
                    "corrected_zones": color_rows(after.outputs["report"]),
                    "gain_rgb": balance.outputs["report"]["applied_gain_rgb"],
                    "reasons": judgment["fail_reasons"],
                })
            return rows
    finally:
        direct.graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Measure raw and corrected images")
    args = parser.parse_args()
    registry = make_registry()
    provenance = build_assets()
    build_project(registry, holds=False)
    build_project(registry, holds=True)
    receipt = {"cast_linear_bgr": CAST_BGR, "images": provenance}
    if args.report:
        receipt["readings"] = replay(registry)
    (HERE / "reference_patch_evaluation.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
