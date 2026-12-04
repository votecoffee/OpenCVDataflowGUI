"""Build fractional and masked translation fixtures with known shifts."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import fourier_shift

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "phase_cross_correlation.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    noise = np.random.default_rng(62).integers(9000, 46000, (115, 143), dtype=np.uint16)
    reference = cv2.GaussianBlur(noise, (0, 0), 1.2)
    cv2.rectangle(reference, (38, 24), (65, 58), 47000, 2)
    cv2.circle(reference, (92, 76), 13, 13000, 2)
    shifted = fourier_shift(np.fft.fftn(reference), (2.35, -4.70))
    fractional = np.rint(np.clip(np.fft.ifftn(shifted).real, 0, 65535)).astype(np.uint16)
    obscured = np.roll(reference, shift=(-9, 14), axis=(0, 1))
    obscured[:, 105:] = 64000
    for name, image in (
        ("reference", reference),
        ("fractional", fractional),
        ("obscured", obscured),
    ):
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        for key, title, top in (
            ("reference", "Reference panel", -80),
            ("fractional", "Subpixel shifted panel", 175),
            ("obscured", "Shifted and partly obscured", 455),
        ):
            add(
                "input.file",
                key,
                title,
                [0, top],
                path=f"assets/{key}.png",
                path_base="project",
                color_format="gray",
                pixel_depth="unchanged",
            )
        add("region.shape", "valid", "Exclude the occluder", [300, 535], rectangle=[0, 0, 105, 115])
        graph.connect("obscured", "image", "valid", "image")
        for key, moving, title, top, border in (
            ("subpixel", "fractional", "Subpixel alignment", -10, "wrap"),
            ("masked", "obscured", "Masked alignment", 325, "constant"),
        ):
            add("skimage.phase_cross_correlation", key, title, [630, top], upsample_factor=20)
            warp = key + "_warp"
            add(
                "cv.warp_affine",
                warp,
                "Apply moving-to-reference transform",
                [975, top],
                border=border,
            )
            graph.connect("reference", "image", key, "reference")
            graph.connect(moving, "image", key, "moving")
            graph.connect(moving, "image", warp, "image")
            graph.connect(key, "alignment_transform", warp, "transform")
        graph.connect("valid", "region", "masked", "moving_region")
        comment = add("layout.comment", "credit", "Check translation direction", [0, -355])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit fixtures by OpenCVDataflowGUI contributors (MIT). "
            "The unmasked warp must move right 4.70 px and up 2.35 px. "
            "The masked warp must move left 14 px and down 9 px."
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
