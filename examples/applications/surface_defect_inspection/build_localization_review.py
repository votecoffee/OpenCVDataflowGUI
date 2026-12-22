"""Build the evaluation-only localization replay for the VisA surface example."""

import json

import cv2
import numpy as np
from build_example import ASSETS, HERE, add, build_tool, prepared_name, write_png

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote


def read_asset(name, mode):
    raw = (ASSETS / name).read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), mode)
    if image is None:
        raise ValueError(f"Could not decode {name}")
    return image


def prepare_localization_pairs(manifest):
    # Keep each photograph and its annotation on the same replay ticket.
    output = ASSETS / "localization"
    output.mkdir(exist_ok=True)
    paths = []
    for row in manifest["selection"]:
        if row["split"] != "test" or not row["mask"]:
            continue
        filename = prepared_name(row)
        image = read_asset(filename, cv2.IMREAD_COLOR)
        mask = read_asset(f"truth-{filename}", cv2.IMREAD_GRAYSCALE)
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Misaligned localization inputs for {filename}")
        path = output / filename
        write_png(path, np.dstack((image, mask)))
        paths.append(path.relative_to(HERE).as_posix())
    return paths


def build_review(registry, paths, *, refinement=None):
    graph = Graph()
    graph.bind_project_dir(HERE)
    graph.example_note = ExampleNote(
        "VisA wax defect localization on four annotated photographs",
        "Compare the frozen inspection mask with the publisher annotation on each ticket. "
        "Inspect missed and extra pixels separately from the inspection verdict.",
    )
    if refinement is not None:
        graph.example_note = ExampleNote(
            "Refine the footprints of confirmed surface defects",
            "Compare original and connected-growth masks on four labeled VisA photographs. "
            "The original inspection still supplies the ticket verdict.",
        )
    source = add(
        graph, registry, "input.file", "replay", "Replay four annotated VisA photos", (0, 80),
        source_mode="files", path_base="project", paths=paths, color_format="bgra",
    )
    source.exposed_outputs = ["image"]
    photo = add(
        graph, registry, "cv.convert", "photo", "Pass BGR pixels to the inspection", (325, -90),
        color_format="bgr",
    )
    truth = add(
        graph, registry, "cv.extract_channel", "truth", "Read the publisher annotation", (325, 280),
        channel="3",
    )
    tool = graph.add(build_tool(registry, expose_footprint_context=refinement is not None))
    tool.position = [655, -90]
    final = add(
        graph, registry, "inspect.final_judgment", "final", "Final surface judgment", (1005, -130),
    )
    final.exposed_inputs, final.exposed_outputs = ["value"], ["judgment"]
    compare = add(
        graph, registry, "inspect.mask_boundary", "localization",
        "Compare detected pixels with annotation", (1005, 155),
        tickets="require_match", check_boundary=False,
    )
    compare.exposed_inputs = ["reference", "sample", "image"]
    compare.exposed_outputs = ["preview", "measurements", "missing", "extra"]
    compare.preview_output = "preview"
    compare.description = (
        "Review-only comparison. Red shows labeled pixels the inspection missed. "
        "Magenta shows detected pixels outside the label. Inspect measurements for overlap and IoU."
    )
    review = add(
        graph, registry, "output.filmstrip_image", "review",
        "Show localization in the filmstrip", (1350, 155),
    )
    note = add(
        graph, registry, "layout.comment", "credits", "VisA holdout · Inspect then compare",
        (0, -300),
    )
    note.node_size = "large"
    note.description = (
        "VisA candle category, Zou et al. (ECCV 2022), CC BY 4.0. "
        "The upper branch consumes the original BGR values and supplies the ticket verdict. "
        "The lower branch compares against the publisher's alpha mask for review. "
        "Source: https://registry.opendata.aws/visa/."
    )
    for src, output, dst, port in (
        (source, "image", photo, "image"),
        (source, "image", truth, "image"),
        (photo, "image", tool, "image"),
        (tool, "report", final, "value"),
        (photo, "image", compare, "image"),
        (tool, "defect_mask", compare, "sample"),
        (truth, "image", compare, "reference"),
    ):
        graph.connect(src.id, output, dst.id, port)
    filename = "localization_review.json"
    if refinement is not None:
        graph.add(refinement)
        refinement.position = [1005, 435]
        grown = add(
            graph, registry, "inspect.mask_boundary", "grown",
            "Compare grown defect footprints with annotation", (1350, 155),
            tickets="require_match", check_boundary=False,
        )
        grown.exposed_inputs = list(compare.exposed_inputs)
        grown.exposed_outputs = list(compare.exposed_outputs)
        grown.preview_output = "preview"
        review.position = [1695, 155]
        compare.name = "Original defect footprint against annotation"
        for src, output, dst, port in (
            (tool, "contrast_map", refinement, "contrast_map"),
            (tool, "inspection_mask", refinement, "inspection_mask"),
            (tool, "defect_mask", refinement, "seed_mask"),
            (photo, "image", grown, "image"),
            (truth, "image", grown, "reference"),
            (refinement, "mask", grown, "sample"),
        ):
            graph.connect(src.id, output, dst.id, port)
        compare = grown
        filename = "footprint_refinement.json"
    graph.connect(compare.id, "preview", review.id, "image")
    try:
        graph.save(HERE / filename)
    finally:
        graph.close()


def main():
    manifest = json.loads((HERE / "source_manifest.json").read_bytes())
    build_review(make_registry(), prepare_localization_pairs(manifest))


if __name__ == "__main__":
    main()
