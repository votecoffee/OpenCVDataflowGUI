"""Build a clean step target and a repeatable noisy observation for TV denoising."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def fixture():
    y, x = np.indices((96, 128))
    clean = np.where(x < 64, 58, 182)
    clean[(x - 30) ** 2 + (y - 62) ** 2 <= 10**2] = 134
    clean[21:77, 94:103] = 90
    noise = np.random.default_rng(816).normal(0, 13, clean.shape)
    return clean.astype(np.uint8), np.rint(np.clip(clean + noise, 0, 255)).astype(np.uint8)


def build(output):
    assets = output / "assets"
    project = output / "tv_denoising.json"
    if assets.exists() or project.exists():
        raise FileExistsError("Choose an empty destination. Existing fixtures are preserved.")
    assets.mkdir(parents=True)
    for name, image in zip(("clean", "noisy"), fixture(), strict=True):
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode {name} fixture")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.position, block.name = position, name
        return block

    try:
        add(
            "input.file",
            "clean",
            "Clean reference",
            [360, -250],
            path="assets/clean.png",
            path_base="project",
            color_format="gray",
        )
        add(
            "input.file",
            "noisy",
            "Noisy observation",
            [0, 250],
            path="assets/noisy.png",
            path_base="project",
            color_format="gray",
        )
        for row, (key, kind, name, settings) in enumerate(
            (
                ("chambolle", "skimage.denoise_tv_chambolle", "TV Chambolle", {"weight": 0.04}),
                ("bregman", "skimage.denoise_tv_bregman", "TV Bregman", {"weight": 8.0}),
                ("tvl1", "cv.denoise_tvl1", "OpenCV TV-L1", {}),
            )
        ):
            y = row * 245
            add(kind, key, name, [360, y], iterations=60, **settings)
            measure = f"{key}_mse"
            add("inspect.image_quality", measure, f"{name} error", [720, y], metric="mse")
            graph.connect("noisy", "image", key, "image")
            graph.connect(key, "image", measure, "image_a")
            graph.connect("clean", "image", measure, "image_b")
        comment = add(
            "layout.comment", "credit", "Compare TV denoisers on a noisy target", [0, -250]
        )
        comment.node_size = "large"
        comment.description = (
            "Original synthetic target by OpenCVDataflowGUI contributors (MIT). Three branches "
            "suppress the same seeded noise. Compare their images and mean squared error "
            "against the clean reference."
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
