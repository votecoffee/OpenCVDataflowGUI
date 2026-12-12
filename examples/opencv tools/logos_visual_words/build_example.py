"""Build original repeated-part fixtures and a vocabulary for LOGOS verification."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

SIZE = (480, 336)
SHIFT = (12, -10)
FEATURE_SETTINGS = {"max_features": 180, "method": "sift"}


def panel(seed):
    rng = np.random.default_rng(seed)
    image = np.full((SIZE[1], SIZE[0]), 36, np.uint8)
    for y in range(60, 300, 55):
        for x in range(54, 440, 60):
            details = rng.integers([-18, -12, 1, 80], [19, 13, 4, 251], (6, 4))
            cx = x + int(rng.integers(-6, 7))
            cy = y + int(rng.integers(-4, 5))
            cv2.rectangle(image, (cx - 22, cy - 15), (cx + 22, cy + 15), 175, -1)
            cv2.circle(image, (cx - 10, cy - 4), 8, 55, -1)
            cv2.circle(image, (cx - 10, cy - 4), 3, 225, -1)
            cv2.rectangle(image, (cx + 1, cy - 7), (cx + 14, cy + 6), 40, -1)
            cv2.line(image, (cx + 10, cy + 6), (cx + 16, cy + 10), 52, 2)
            for dx, dy, radius, tone in details.tolist():
                cv2.circle(image, (cx + dx, cy + dy), radius, tone, -1)
    return image


def make_fixtures(output, registry):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    query = panel(16)
    distractor = panel(17)
    affine = np.float32([[1, 0, SHIFT[0]], [0, 1, SHIFT[1]]])
    train = cv2.warpAffine(query, affine, SIZE, borderValue=36)
    train[35:220, 292:400] = distractor[35:220, 292:400]
    noise = np.random.default_rng(561).integers(-1, 2, train.shape)
    train = np.clip(train.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    vocabulary_image = cv2.GaussianBlur(panel(56), (3, 3), 0.45)
    for name, image in (
        ("query", query),
        ("train", train),
        ("distractor", distractor),
        ("vocabulary-training", vocabulary_image),
    ):
        ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not ok:
            raise OSError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    detector = registry.create("ml.visual_features", parameters=FEATURE_SETTINGS)
    trainer = registry.create("ml.bow_train", parameters={"words": 16})
    try:
        features = detector.execute({"image": vocabulary_image})
        if features is None or not features.passed:
            raise RuntimeError(detector.error or "Could not detect vocabulary features")
        fitted = trainer.execute({"features": features.outputs["features"]})
        if fitted is None or not fitted.passed:
            raise RuntimeError(trainer.error or "Could not train vocabulary")
        (assets / "codebook.json").write_text(
            json.dumps(fitted.outputs["model"], indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    finally:
        detector.close()
        trainer.close()


def build_graph(output, registry, target, minimum_pairs):
    graph = Graph()

    def add(kind, key, title, pos, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, list(pos)
        return block

    try:
        note = add("layout.comment", "note", "Verify visual words with LOGOS", (10, -220))
        note.node_size = "large"
        note.description = (
            "Run Once. A codebook trained from a separate synthetic panel assigns "
            "visual words to SIFT keypoints. LOGOS verifies their scale, orientation, "
            "and neighbors. Open Review matches to see the surviving pairs. "
            "Original MIT fixtures."
        )
        for role, filename, top in (("query", "query", 40), ("train", target, 365)):
            source = add(
                "input.file",
                role,
                f"{filename.title()} panel",
                (10, top),
                path=f"assets/{filename}.png",
                path_base="project",
                color_format="gray",
            )
            source.exposed_outputs = ("image",)
            detector = add(
                "ml.visual_features",
                f"{role}_features",
                f"{role.title()} SIFT",
                (275, top),
                **FEATURE_SETTINGS,
            )
            detector.exposed_inputs = ("image",)
            detector.exposed_outputs = ("features", "count", "image")
            graph.connect(role, "image", detector.id, "image")
        load = add(
            "ml.bow_load",
            "codebook",
            "Load pinned vocabulary",
            (275, 675),
            path="assets/codebook.json",
        )
        match = add(
            "inspect.match_logos",
            "logos",
            "Verify spatial support",
            (550, 260),
            min_matches=minimum_pairs,
        )
        graph.connect("query_features", "features", match.id, "query")
        graph.connect("train_features", "features", match.id, "train")
        graph.connect(load.id, "model", match.id, "model")
        final = add("inspect.final_judgment", "judgment", "Judge panel match", (1100, 260))
        final.exposed_inputs = ("value",)
        graph.connect(match.id, "count", final.id, "value")
        review = add(
            "inspect.review_matches",
            "review",
            "Review matches",
            (1100, -60),
            max_pairs=120,
        )
        graph.connect("query", "image", review.id, "query_image")
        graph.connect("train", "image", review.id, "train_image")
        graph.connect(match.id, "matches", review.id, "matches")
        if target == "train":
            fit = add(
                "inspect.affine",
                "fit",
                "Fit verified panel shift",
                (825, 35),
                model="partial",
                min_inlier_ratio=0.75,
            )
            graph.connect(match.id, "matches", fit.id, "matches")
            graph.connect(fit.id, "transform", review.id, "fit")
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise RuntimeError(checked["issues"])
        filename = "matching_panel.json" if target == "train" else "lookalike_panel.json"
        graph.save(output / filename)
    finally:
        graph.close()


def build(output):
    registry = builtin_registry()
    make_fixtures(output, registry)
    for target in ("train", "distractor"):
        build_graph(output, registry, target, minimum_pairs=40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
