"""Build an occluded plate pair with known affine geometry and held-out marks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

AFFINE = np.array([[1.006, 0.045, 8], [-0.038, 0.989, 2]])
MARKS = [[151, 100], [85, 132], [278, 127], [324, 178], [181, 231]]
TARGET_SIZE = (368, 266)


def make_assets(assets):
    original = Path(__file__).resolve().parents[1] / "line_descriptors/assets/query.png"
    query = cv2.imdecode(np.fromfile(original, np.uint8), cv2.IMREAD_GRAYSCALE)
    for point in MARKS:
        cv2.circle(query, tuple(point), 3, 240, -1)
    train = cv2.warpAffine(query, AFFINE, TARGET_SIZE, borderValue=26)
    cv2.rectangle(train, (60, 70), (130, 96), 26, -1)
    cv2.line(train, (14, 116), (73, 137), 172, 3)
    cv2.line(train, (254, 22), (327, 42), 188, 2)
    for name, image in (("query", query), ("train", train)):
        ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not ok:
            raise OSError(f"Could not encode the {name} view")
        (assets / f"{name}.png").write_bytes(encoded.tobytes())
    truth = {
        "affine": AFFINE.tolist(),
        "query_marks": MARKS,
        "train_marks": (np.asarray(MARKS) @ AFFINE[:, :2].T + AFFINE[:, 2]).tolist(),
    }
    (assets / "truth.json").write_text(
        json.dumps(truth, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def build(output):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    make_assets(assets)
    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, list(position)
        return block

    try:
        note = add("layout.comment", "note", "Register the partially occluded plate", (20, -250))
        note.node_size = "large"
        note.description = (
            "Run Once. The Train view has affine distortion, an occlusion, and added edges. "
            "Review the accepted and rejected line pairs, then inspect the warped Query view. "
            "The five small dots are held-out marks."
        )
        for role, y in (("query", 35), ("train", 310)):
            add(
                "input.file",
                role,
                f"{role.title()} view",
                (20, y),
                path=f"assets/{role}.png",
                path_base="project",
                color_format="gray",
            )
            lines = add(
                "inspect.line_descriptors",
                f"{role}_lines",
                f"{role.title()} line features",
                (300, y),
                min_length=22,
                max_features=96,
            )
            lines.exposed_outputs = ("image", "features")
            graph.connect(role, "image", lines.id, "image")
        match = add(
            "inspect.match_line_descriptors",
            "match",
            "Match candidate lines",
            (565, 125),
            mode="ratio",
            ratio=0.94,
            max_distance=112,
        )
        fit = add(
            "inspect.register_line_matches",
            "fit",
            "Fit Query to Train",
            (805, 120),
            ransac_pixels=2.0,
        )
        review = add("inspect.review_matches", "review", "Review line inliers", (1060, -110))
        warp = add(
            "cv.warp_affine",
            "warp",
            "Warp Query to Train",
            (1060, 165),
            width=TARGET_SIZE[0],
            height=TARGET_SIZE[1],
            border_value=26,
        )
        marks = add(
            "cv.transform_points",
            "marks",
            "Transfer held-out marks",
            (1060, 425),
            pixel_points=MARKS,
        )
        for role in ("query", "train"):
            graph.connect(f"{role}_lines", "features", match.id, role)
            graph.connect(f"{role}_lines", "image", review.id, f"{role}_image")
        graph.connect(match.id, "matches", fit.id, "matches")
        graph.connect(match.id, "matches", review.id, "matches")
        graph.connect(fit.id, "fit", review.id, "fit")
        graph.connect(fit.id, "transform", warp.id, "transform")
        graph.connect(fit.id, "transform", marks.id, "transform")
        graph.connect("query", "image", warp.id, "image")
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise RuntimeError(checked["issues"])
        graph.save(output / "line_registration.json")
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
