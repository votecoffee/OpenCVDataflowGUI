"""Build a masked uint16 volume and demonstrate median and population filters."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_rank_filter.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    mask = np.zeros((13, 21, 29), np.uint8)
    mask[3:10, 5:16, 8:21] = 255
    signal = np.where(mask != 0, 310, 45).astype(np.uint16)
    signal[6, 10, 14] = 850
    volume = sitk.GetImageFromArray(signal)
    volume.SetOrigin((2.5, -8.0, 16.0))
    volume.SetSpacing((0.4, 0.8, 1.6))
    volume.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    volume.SetMetaData("fixture", "synthetic volume with masked impulse")
    selection = sitk.GetImageFromArray(mask)
    selection.CopyInformation(volume)
    for name, image in (("source", volume), ("mask", selection)):
        sitk.WriteImage(image, str(assets / f"{name}.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        for key, title, y in (
            ("source", "Load noisy volume", 0),
            ("mask", "Load object mask", 250),
        ):
            add("input.simpleitk", key, title, [0, y], path=f"assets/{key}.mha")
        for method, title, y in (
            ("median", "Remove the bright voxel", 0),
            ("pop", "Count contributing neighbors", 250),
        ):
            rank = add("skimage.rank_volume", method, title, [340, y], operation=method)
            preview = add(
                "sitk.to_opencv",
                f"slice_{method}",
                "Inspect center slice",
                [700, y],
                slice_index=6,
            )
            graph.connect("source", "image", rank.id, "image")
            graph.connect("mask", "image", rank.id, "mask")
            graph.connect("mask", "image", rank.id, "output_mask")
            graph.connect(rank.id, "image", preview.id, "image")
        note = add("layout.comment", "credit", "Compare median and population", [0, -270])
        note.node_size = "large"
        note.description = (
            "Original synthetic volume and mask by OpenCVDataflowGUI contributors (MIT). "
            "The median returns 310 at the bright voxel. Population counts the selected "
            "neighbors, including the center when selected."
        )
        validated = validate_graph(graph)
        if not validated["valid"]:
            raise ValueError(validated["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
