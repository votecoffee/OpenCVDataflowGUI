"""Build a calibrated branched tube and compare its source and skeleton slices."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_skeletonization.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)

    signal = np.zeros((23, 21, 37), np.uint8)
    signal[2:21, 8:13, 5:10] = 255
    signal[9:14, 8:13, 5:33] = 255
    image = sitk.GetImageFromArray(signal)
    image.SetOrigin((2.5, -8.0, 16.0))
    image.SetSpacing((0.4, 0.8, 1.6))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    image.SetMetaData("fixture", "synthetic branched tube")
    sitk.WriteImage(image, str(assets / "branched_tube.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load branched tube",
            [0, 195],
            path="assets/branched_tube.mha",
        )
        skeleton = add("skimage.skeletonize_volume", "skeleton", "Thin with Lee", [345, 195])
        skeleton.exposed_inputs = ["image"]
        skeleton.preview_output = "mask"
        for key, name, block, port, y in (
            ("before", "Tube center slice", source, "image", 0),
            ("after", "Skeleton center slice", skeleton, "mask", 195),
        ):
            preview = add("sitk.to_opencv", key, name, [690, y], axis="y", slice_index=10)
            graph.connect(block.id, port, preview.id, "image")
        graph.connect(source.id, "image", skeleton.id, "image")
        note = add("layout.comment", "credit", "Compare tube and skeleton", [0, -30])
        note.node_size = "large"
        note.description = (
            "Original synthetic tube by OpenCVDataflowGUI contributors (MIT). "
            "Lee thinning reduces 1,050 foreground voxels to a connected skeleton "
            "of 39. Both previews show the same XZ slice."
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
