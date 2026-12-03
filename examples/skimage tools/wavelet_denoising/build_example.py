"""Build an odd-sized inspection target for wavelet and cycle-spin comparison."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def fixture():
    y, x = np.indices((97, 129))
    clean = np.where(x < 62, 60, 165)
    clean[(x - 35) ** 2 + (y - 57) ** 2 <= 13**2] = 145
    clean[19:68, 89:98] = 100
    clean[(y > 71) & (x > 69) & (x < 118)] = 191
    noise = np.random.default_rng(71532).normal(0, 15, clean.shape)
    noisy = np.rint(np.clip(clean + noise, 0, 255)).astype(np.uint8)
    return clean.astype(np.uint8), noisy


def build(output):
    assets = output / "assets"
    project = output / "wavelet_denoising.json"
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
        branches = (
            ("bayes", "skimage.denoise_wavelet", "BayesShrink", {"method": "BayesShrink"}),
            ("visu", "skimage.denoise_wavelet", "VisuShrink", {"method": "VisuShrink"}),
            (
                "cycled",
                "skimage.cycle_spin",
                "BayesShrink with 16 shifts",
                {"shift_y": 3, "shift_x": 3, "workers": 2},
            ),
        )
        for row, (key, kind, name, options) in enumerate(branches):
            y = row * 245
            add(kind, key, name, [360, y], wavelet="haar", levels=2, **options)
            metric = f"{key}_mse"
            add("inspect.image_quality", metric, f"{name} error", [720, y], metric="mse")
            graph.connect("noisy", "image", key, "image")
            graph.connect(key, "image", metric, "image_a")
            graph.connect("clean", "image", metric, "image_b")
        comment = add("layout.comment", "credit", "Wavelet denoising and cycle spinning", [0, -250])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic images by OpenCVDataflowGUI contributors (MIT). Compare two "
            "wavelet threshold rules and the effect of averaging 16 spatial shifts."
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
