"""Build the 2D or calibrated 3D morphological active contour comparison."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import sitk_module


def _target(grid):
    truth = grid <= 1
    smooth = gaussian_filter(truth.astype(float), 1.0)
    noise = np.random.default_rng(681).normal(0, 0.016, truth.shape)
    samples = np.clip(0.19 + 0.57 * smooth + noise, 0, 1)
    return np.rint(samples * 65535).astype(np.uint16), truth


def _build_image(graph, add, assets):
    y, x = np.indices((80, 108))
    samples, truth = _target(((y - 42) / 20) ** 2 + ((x - 54) / 28) ** 2)
    for name, pixels in (("target", samples), ("truth", truth.astype(np.uint8) * 255)):
        ok, png = cv2.imencode(".png", pixels)
        if not ok:
            raise ValueError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())
    add(
        "input.file",
        "image",
        "16-bit blurred target",
        [0, 0],
        path="assets/target.png",
        path_base="project",
        color_format="gray",
        pixel_depth="unchanged",
    )
    add(
        "region.shape",
        "seed",
        "Edit starter circle",
        [320, 0],
        shape="circle",
        center=[54, 42],
        radius=17,
    )
    add(
        "skimage.morphological_chan_vese",
        "chan",
        "Fit region intensities",
        [650, -116],
        iterations=24,
    )
    add(
        "skimage.morphological_geodesic_active_contour",
        "geodesic",
        "Grow to the edge stops",
        [650, 144],
        iterations=24,
        sigma=1.0,
        alpha=70.0,
        threshold_mode="manual",
        threshold=0.47,
        balloon=1.0,
    )
    graph.connect("image", "image", "seed", "image")
    for key in ("chan", "geodesic"):
        graph.connect("image", "image", key, "image")
        graph.connect("seed", "region", key, "region")


def _build_volume(graph, add, assets):
    z, y, x = np.indices((24, 32, 40))
    radius = ((z - 12) / 8) ** 2 + ((y - 16) / 11) ** 2 + ((x - 20) / 14) ** 2
    samples, truth = _target(radius)
    seed = (radius <= 0.75**2).astype(np.uint8)
    sitk = sitk_module()
    for name, pixels in (("target", samples), ("seed", seed), ("truth", truth.astype(np.uint8))):
        volume = sitk.GetImageFromArray(pixels)
        volume.SetSpacing((0.55, 0.7, 1.25))
        volume.SetOrigin((9.0, -3.0, 2.0))
        volume.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(volume, str(assets / f"{name}.mha"), True)
    add("input.simpleitk", "image", "Anisotropic ellipsoid", [0, 0], path="assets/target.mha")
    add("input.simpleitk", "seed", "Small initial ellipsoid", [0, 222], path="assets/seed.mha")
    add("input.simpleitk", "truth", "Independent reference", [0, 444], path="assets/truth.mha")
    add(
        "skimage.morphological_chan_vese_volume",
        "chan",
        "Fit voxel regions",
        [345, -68],
        seed_alignment="physical_grid",
        iterations=24,
    )
    add(
        "skimage.morphological_geodesic_active_contour_volume",
        "geodesic",
        "Grow to edge stops in 3D",
        [345, 215],
        seed_alignment="physical_grid",
        iterations=24,
        sigma=1.0,
        alpha=70.0,
        threshold_mode="manual",
        threshold=0.47,
        balloon=1.0,
    )
    for key, top, minimum_dice in (("chan", -68, 0.98), ("geodesic", 215, 0.95)):
        score = f"{key}_score"
        add(
            "sitk.label_overlap",
            score,
            "Measure reference overlap",
            [696, top],
            label=1,
            minimum_dice=minimum_dice,
        )
        graph.connect("image", "image", key, "image")
        graph.connect("seed", "image", key, "mask")
        graph.connect(key, "mask", score, "image")
        graph.connect("truth", "image", score, "reference")
    add(
        "sitk.to_opencv",
        "slice",
        "Review edge-driven center slice",
        [696, 492],
        axis="z",
        slice_index=12,
    )
    graph.connect("geodesic", "mask", "slice", "image")


def build(output, *, volume=False):
    filename = "morphological_contour_volume.json" if volume else "morphological_contours.json"
    project, assets = output / filename, output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        if volume:
            _build_volume(graph, add, assets)
        else:
            _build_image(graph, add, assets)
        comment = add("layout.comment", "credit", "Morphological active contours", [0, -324])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic data and reference by OpenCVDataflowGUI contributors (MIT). "
            "Compare region-driven and edge-driven evolution starting from the same seed."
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
    parser.add_argument("--volume", action="store_true")
    args = parser.parse_args()
    build(args.output, volume=args.volume)
