"""Build a known-translation example for scikit-image DAISY."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

TRANSLATION = [[1, 0, 12], [0, 1, 12], [0, 0, 1]]


def build(output):
    project, assets = output / "dense_daisy.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    noise = np.random.default_rng(61).integers(2000, 58000, (156, 188), dtype=np.uint16)
    original = cv2.GaussianBlur(noise, (0, 0), 1.1)
    cv2.rectangle(original, (51, 40), (85, 67), 8000, 2)
    cv2.circle(original, (117, 84), 15, 54000, 2)
    shifted = np.roll(original, shift=(12, 12), axis=(0, 1))
    for name, image in (("query", original), ("train", shifted)):
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode the {name} fixture")
        (assets / f"{name}.png").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "inspect.match_descriptor_radius",
            "match",
            "Match DAISY rows by L2",
            [950, -65],
            max_distance=0.001,
            max_neighbors=1,
        )
        add(
            "inspect.evaluate_features",
            "evaluate",
            "Verify the known translation",
            [1270, -65],
            reference_transform=TRANSLATION,
            reprojection_tolerance=0.1,
            match_threshold=0.001,
            minimum_correspondences=63,
            minimum_precision=1.0,
            minimum_recall=1.0,
        )
        for key, top, offset in (("query", -180, 0), ("train", 200, 12)):
            image, region = key + "_image", key + "_region"
            add(
                "input.file",
                image,
                f"{key.title()} texture",
                [0, top],
                path=f"assets/{key}.png",
                path_base="project",
                color_format="gray",
                pixel_depth="unchanged",
            )
            add(
                "region.shape",
                region,
                "Interior grid support",
                [320, top],
                rectangle=[32 + offset, 32 + offset, 97, 73],
            )
            add(
                "skimage.daisy",
                key,
                f"{key.title()} descriptors",
                [638, top],
                radius=8,
                step=12,
                rings=2,
                histograms=6,
                orientations=6,
                normalization="l2",
                show_histograms=True,
                preview_index=31,
            )
            graph.connect(image, "image", region, "image")
            graph.connect(image, "image", key, "image")
            graph.connect(region, "region", key, "region")
            graph.connect(key, "features", "match", key)
            graph.connect(key, "features", "evaluate", key)
            graph.connect(image, "image", "evaluate", key + "_image")
        graph.connect("match", "matches", "evaluate", "matches")
        comment = add("layout.comment", "credit", "Match a 12-pixel shift on both axes", [0, -460])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit texture by OpenCVDataflowGUI contributors (MIT). "
            "The train texture and its selected region are shifted 12 pixels right and down."
        )
        check = validate_graph(graph)
        if not check["valid"]:
            raise ValueError(check["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
