"""Generate independent 2D and calibrated-volume fixtures for convex hull masks."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import sitk_module


def _image_example(graph, add, assets):
    silhouette = np.zeros((73, 111), np.uint8)
    silhouette[10:59, 12:18] = 255
    silhouette[10:59, 46:52] = 255
    silhouette[53:59, 12:52] = 255
    silhouette[22:28, 28:35] = 255
    silhouette[16:45, 77:83] = 255
    silhouette[39:45, 77:98] = 255
    ok, png = cv2.imencode(".png", silhouette)
    if not ok:
        raise ValueError("Could not encode the silhouette")
    (assets / "silhouette.png").write_bytes(png.tobytes())
    add(
        "input.file",
        "silhouette",
        "Three objects, one inside a U",
        [0, 0],
        path="assets/silhouette.png",
        path_base="project",
        color_format="gray",
        pixel_depth="uint8",
    )
    add("skimage.convex_hull_image", "global", "Hull across all objects", [335, -91])
    add(
        "skimage.convex_hull_object",
        "objects",
        "Hull per connected object",
        [335, 172],
        connectivity="4",
    )
    for key in ("global", "objects"):
        graph.connect("silhouette", "image", key, "image")


def _volume_example(graph, add, assets):
    mask = np.zeros((13, 16, 24), np.uint8)
    mask[3:10, 4:12, 3:8] = 1
    mask[3:10, 4:12, 15:20] = 1
    sitk = sitk_module()
    volume = sitk.GetImageFromArray(mask)
    volume.SetSpacing((0.45, 0.6, 1.4))
    volume.SetOrigin((4.0, -8.0, 3.0))
    volume.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(volume, str(assets / "two_blocks.mha"), True)
    add("input.simpleitk", "source", "Two disjoint 3D blocks", [0, 0], path="assets/two_blocks.mha")
    add("skimage.convex_hull_volume", "hull", "Fill between blocks", [330, 0])
    add("sitk.to_opencv", "slice", "Hull center slice", [660, -65], axis="z", slice_index=6)
    add("sitk.to_opencv", "added_slice", "Added voxel slice", [660, 190], axis="z", slice_index=6)
    graph.connect("source", "image", "hull", "image")
    graph.connect("hull", "mask", "slice", "image")
    graph.connect("hull", "added", "added_slice", "image")


def build(output, *, volume=False):
    filename = "convex_hull_volume.json" if volume else "convex_hull_masks.json"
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
            _volume_example(graph, add, assets)
        else:
            _image_example(graph, add, assets)
        comment = add("layout.comment", "credit", "Convex hull masks", [0, -260])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic fixtures by OpenCVDataflowGUI contributors (MIT). "
            "The added mask shows how the hull extends beyond the source foreground."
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
