"""Build the VisA wax-surface inspection replay and reusable ToolBlock."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
SIZE = (642, 584)


def prepared_name(row):
    branch = "setup" if row["split"] == "train" else "test"
    return f"{branch}-{row['label']}-{Path(row['image']).stem}.png"


def checked_image(source, name, manifest):
    raw = (source / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["original_files"][name]["sha256"]:
        raise ValueError(f"VisA source checksum changed for {name}")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read VisA member {name}")
    return image


def write_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    path.write_bytes(encoded.tobytes())


def prepare_assets(source, manifest):
    ASSETS.mkdir(exist_ok=True)
    for row in manifest["selection"]:
        image = checked_image(source, row["image"], manifest)
        write_png(
            ASSETS / prepared_name(row), cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
        )
        if row["mask"]:
            mask = checked_image(source, row["mask"], manifest)
            positive = np.any(mask != 0, axis=2) if mask.ndim == 3 else mask != 0
            binary = positive.astype(np.uint8) * 255
            write_png(
                ASSETS / ("truth-" + prepared_name(row)),
                cv2.resize(binary, SIZE, interpolation=cv2.INTER_NEAREST),
            )


def add(graph, registry, kind, id_, name, position, **parameters):
    block = graph.add(registry.create(kind, block_id=id_, parameters=parameters))
    block.name, block.position = name, list(position)
    return block


def build_tool(registry, *, expose_footprint_context=False):
    graph = Graph()
    route = add(graph, registry, "flow.split", "route", "Share ticketed color image", (0, 170))
    route.exposed_outputs = ["branch_1", "branch_2"]
    gray = add(graph, registry, "cv.gray", "gray", "Convert to grayscale", (280, 0))
    smooth = add(
        graph, registry, "cv.median_blur", "smooth", "Suppress thin specks", (555, 0), kernel=5
    )
    foreground = add(
        graph, registry, "cv.threshold", "wax", "Select bright material", (830, -230), value=140.0
    )
    fill = add(
        graph,
        registry,
        "cv.morphology",
        "fill",
        "Fill small holes in the surface mask",
        (1110, -230),
        operation="close",
        kernel=19,
    )
    erode = add(
        graph,
        registry,
        "cv.morphology",
        "interior",
        "Exclude silhouettes and rims",
        (1390, -230),
        operation="erode",
        kernel=33,
    )
    coverage = add(
        graph,
        registry,
        "inspect.components",
        "coverage",
        "Check the four observed surfaces",
        (1670, -230),
        min_area=15000,
        expected_count=4,
    )
    contrast = add(
        graph,
        registry,
        "cv.morphology",
        "contrast",
        "Find broad dark marks",
        (830, 110),
        operation="blackhat",
        kernel=45,
    )
    threshold = add(
        graph,
        registry,
        "cv.threshold",
        "anomaly",
        "Threshold local dark contrast",
        (1950, 100),
        value=16.0,
    )
    clean = add(
        graph,
        registry,
        "cv.morphology",
        "clean",
        "Reject very thin differences",
        (2230, 75),
        operation="open",
        kernel=5,
    )
    defects = add(
        graph,
        registry,
        "inspect.components",
        "defects",
        "Judge flagged patches",
        (2510, 75),
        min_area=48,
        expected_count=0,
    )
    review = add(
        graph,
        registry,
        "cv.overlay_result_graphics",
        "overlay",
        "Mark detected patches",
        (2790, 260),
    )
    for block in (gray, smooth, foreground, fill, erode, coverage, contrast, clean, defects):
        block.exposed_inputs = ["image"]
    for block in (gray, smooth, foreground, fill, erode, contrast, clean):
        block.exposed_outputs = ["image"]
    coverage.exposed_outputs = ["mask", "count"]
    defects.exposed_outputs = ["mask", "data", "result_graphics"]
    threshold.exposed_inputs = ["image", "mask"]
    threshold.exposed_outputs = ["image"]
    review.exposed_inputs = ["image", "graphics_1"]
    for source, output, target, input_ in (
        (route, "branch_1", gray, "image"),
        (gray, "image", smooth, "image"),
        (smooth, "image", foreground, "image"),
        (foreground, "image", fill, "image"),
        (fill, "image", erode, "image"),
        (erode, "image", coverage, "image"),
        (smooth, "image", contrast, "image"),
        (contrast, "image", threshold, "image"),
        (coverage, "mask", threshold, "mask"),
        (threshold, "image", clean, "image"),
        (clean, "image", defects, "image"),
        (route, "branch_2", review, "image"),
        (defects, "result_graphics", review, "graphics_1"),
    ):
        graph.connect(source.id, output, target.id, input_)
    outputs = {
        "report": Binding(defects.id, "data"),
        "defect_mask": Binding(defects.id, "mask"),
        "surface_count": Binding(coverage.id, "count"),
        "overlay": Binding(review.id, "image"),
    }
    if expose_footprint_context:
        outputs.update(
            contrast_map=Binding(contrast.id, "image"),
            inspection_mask=Binding(coverage.id, "mask"),
        )
    tool = ToolBlock(
        graph,
        {"image": Binding(route.id, "value")},
        outputs,
        parameter_bindings={
            "surface_threshold": ParameterBinding(foreground.id, "value"),
            "surface_min_area": ParameterBinding(coverage.id, "min_area"),
            "expected_surfaces": ParameterBinding(coverage.id, "expected_count"),
            "edge_margin_kernel": ParameterBinding(erode.id, "kernel"),
            "dark_feature_kernel": ParameterBinding(contrast.id, "kernel"),
            "dark_contrast_threshold": ParameterBinding(threshold.id, "value"),
            "defect_min_area": ParameterBinding(defects.id, "min_area"),
        },
        block_id="surface",
    )
    tool.name = "Inspect surface for dark marks"
    tool.description = "Local dark contrast inside bright surfaces, with a surface-count check."
    tool.position = [330, 35]
    tool.preview_output = "overlay"
    return tool


def build_project(registry, manifest):
    graph = Graph()
    graph.bind_project_dir(HERE)
    test = [row for row in manifest["selection"] if row["split"] == "test"]
    source = add(
        graph,
        registry,
        "input.file",
        "replay",
        "Replay eight VisA test images",
        (0, 35),
        source_mode="files",
        path_base="project",
        paths=[f"assets/{prepared_name(row)}" for row in test],
    )
    source.exposed_outputs = ["image"]
    tool = graph.add(build_tool(registry))
    final = add(
        graph, registry, "inspect.final_judgment", "final", "Final surface judgment", (690, 35)
    )
    final.exposed_inputs, final.exposed_outputs = ["value"], ["judgment"]
    review = add(
        graph,
        registry,
        "output.filmstrip_image",
        "review",
        "Show marked surface in filmstrip",
        (690, 230),
    )
    note = add(
        graph, registry, "layout.comment", "credits", "VisA wax surface photographs", (0, 295)
    )
    note.description = (
        "Visual Anomaly (VisA), Zou et al., CC BY 4.0. Eight test photographs remain separate "
        "from the six normal setup images. The evaluation-only masks are not used by this graph."
    )
    note.node_size = "large"
    graph.connect(source.id, "image", tool.id, "image")
    graph.connect(tool.id, "report", final.id, "value")
    graph.connect(tool.id, "overlay", review.id, "image")
    graph.validation_sets = [
        {
            "id": "visa_surface_holdout",
            "name": "VisA surface holdout",
            "source": source.id,
            "judgment": final.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": Path(prepared_name(row)).stem,
                    "path": f"assets/{prepared_name(row)}",
                    "image_sha256": hashlib.sha256(
                        (ASSETS / prepared_name(row)).read_bytes()
                    ).hexdigest(),
                    "expectation": "must_pass" if row["label"] == "normal" else "must_fail",
                }
                for row in test
            ],
        }
    ]
    graph.save(HERE / "project.json")
    (HERE / "toolblocks").mkdir(exist_ok=True)
    tool.export(HERE / "toolblocks/surface_defect_inspection.toolblock.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional pinned archive member cache")
    args = parser.parse_args()
    manifest = json.loads((HERE / "source_manifest.json").read_bytes())
    if args.source is not None:
        prepare_assets(args.source, manifest)
    build_project(make_registry(), manifest)


if __name__ == "__main__":
    main()
