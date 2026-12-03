"""Build reconstruction examples for a 16-bit plate or an anisotropic voxel grid."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import sitk_module


def _image_example(graph, add, assets):
    panel = np.full((80, 104), 4000, np.uint16)
    panel[15:65, 18:72] = 38000
    panel[28:51, 34:53] = 16000
    panel[44:47, 64:67] = 7000
    panel[9:12, 79:82] = 24000
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the plate")
    (assets / "plate.png").write_bytes(png.tobytes())
    add(
        "input.file",
        "image",
        "Plate with speck and pinhole",
        [0, 0],
        path="assets/plate.png",
        path_base="project",
        color_format="gray",
        pixel_depth="unchanged",
    )
    for seed, title, action, key, method, top in (
        ("eroded", "Erode bright seed", "erode", "open", "dilation", -126),
        ("dilated", "Dilate dark seed", "dilate", "close", "erosion", 158),
    ):
        add("cv.morphology", seed, title, [320, top], operation=action, shape="rect", kernel=5)
        add(
            "skimage.reconstruction",
            key,
            f"Reconstruct by {method}",
            [650, top],
            method=method,
            shape="cross",
        )
        graph.connect("image", "image", seed, "image")
        graph.connect("image", "image", key, "mask")
        graph.connect(seed, "image", key, "seed")


def _volume_example(graph, add, assets):
    mask = np.full((13, 14, 18), 800, np.uint16)
    mask[2:5, 2:6, 2:7] = 37000
    mask[5:8, 6:9, 7:11] = 29000
    mask[8:11, 9:12, 13:16] = 23000
    seed = np.full_like(mask, 800)
    seed[3, 3, 4] = 32000
    sitk = sitk_module()
    for name, samples in (("mask", mask), ("seed", seed)):
        volume = sitk.GetImageFromArray(samples)
        volume.SetSpacing((0.65, 0.9, 1.8))
        volume.SetOrigin((4.0, -8.0, 3.0))
        volume.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(volume, str(assets / f"{name}.mha"), True)
    add("input.simpleitk", "mask", "Intensity constraints", [0, 0], path="assets/mask.mha")
    add("input.simpleitk", "seed", "Single bright seed", [0, 235], path="assets/seed.mha")
    for key, title, connectivity, top in (
        ("face", "Face neighbors", "6", -56),
        ("corner", "Face, edge and corner neighbors", "26", 230),
    ):
        add(
            "skimage.reconstruction_volume",
            key,
            title,
            [340, top],
            alignment="physical_grid",
            connectivity=connectivity,
        )
        view = f"{key}_slice"
        add(
            "sitk.to_opencv",
            view,
            "Slice through corner-only region",
            [680, top],
            axis="z",
            slice_index=6,
        )
        graph.connect("mask", "image", key, "mask")
        graph.connect("seed", "image", key, "seed")
        graph.connect(key, "image", view, "image")


def build(output, *, volume=False):
    filename = "reconstruction_volume.json" if volume else "morphological_reconstruction.json"
    project, assets = output / filename, output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        if volume:
            _volume_example(graph, add, assets)
        else:
            _image_example(graph, add, assets)
        comment = add("layout.comment", "credit", "Morphological reconstruction", [0, -258])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic fixtures by OpenCVDataflowGUI contributors (MIT). "
            "The seed supplies the intensities that can spread. The mask constrains each sample."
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
