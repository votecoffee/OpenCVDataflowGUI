"""Generate a clean target and an observation blurred by a known spatial PSF."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import convolve2d

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def fixture():
    y, x = np.indices((96, 128))
    clean = np.full(x.shape, 9, dtype=np.uint8)
    clean[19:73, 17:43] = 151
    clean[(x - 84) ** 2 + (y - 39) ** 2 <= 15**2] = 211
    clean[51:70, 90:114] = 101
    clean[66:73, 62:83] = 228
    axis = cv2.getGaussianKernel(9, 1.8)
    blurred = convolve2d(clean, axis @ axis.T, mode="same", boundary="wrap")
    noise = np.random.default_rng(81201).normal(0, 0.85, clean.shape)
    observation = np.rint(np.clip(blurred + noise, 0, 255)).astype(np.uint8)
    return clean, observation


def build(output):
    assets = output / "assets"
    project = output / "deconvolution.json"
    if assets.exists() or project.exists():
        raise FileExistsError("Choose an empty destination. Existing fixtures are preserved.")
    assets.mkdir(parents=True)
    for name, image in zip(("clean", "blurred"), fixture(), strict=True):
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
            "blurred",
            "Blurred observation",
            [0, 20],
            path="assets/blurred.png",
            path_base="project",
            color_format="gray",
        )
        add(
            "cv.point_spread_function",
            "psf",
            "Known Gaussian PSF",
            [0, 290],
            sigma_x=1.8,
            sigma_y=1.8,
        )
        branches = (
            ("lucy", "skimage.richardson_lucy", "Richardson–Lucy", {"iterations": 24}),
            ("wiener", "skimage.wiener", "Wiener–Hunt", {"balance": 0.003}),
            (
                "gibbs",
                "skimage.unsupervised_wiener",
                "Unsupervised Wiener–Hunt",
                {"maximum_iterations": 70, "seed": 81},
            ),
        )
        for row, (key, kind, name, settings) in enumerate(branches):
            y = row * 245
            add(kind, key, name, [360, y], **settings)
            metric = f"{key}_mse"
            add("inspect.image_quality", metric, f"{name} error", [720, y], metric="mse")
            graph.connect("blurred", "image", key, "image")
            graph.connect("psf", "psf", key, "psf")
            graph.connect(key, "image", metric, "image_a")
            graph.connect("clean", "image", metric, "image_b")
        comment = add("layout.comment", "credit", "Restore a target with known blur", [0, -250])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic target by OpenCVDataflowGUI contributors (MIT). Three solvers "
            "receive the same blurred image and centered Gaussian PSF. Compare their error "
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
