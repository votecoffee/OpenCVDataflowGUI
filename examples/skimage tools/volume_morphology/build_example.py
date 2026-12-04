"""Build a calibrated volume with a bright speck and dark interior voxel."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_morphology.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    signal = np.zeros((17, 25, 33), np.uint16)
    signal[5:12, 9:16, 13:20] = 310
    signal[8, 12, 16] = 34
    signal[8, 3, 4] = 850
    image = sitk.GetImageFromArray(signal)
    image.SetOrigin((2.5, -8.0, 16.0))
    image.SetSpacing((0.4, 0.8, 1.6))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    image.SetMetaData("fixture", "synthetic box with bright speck and dim voxel")
    sitk.WriteImage(image, str(assets / "box_with_defects.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load box with two defects",
            [0, 200],
            path="assets/box_with_defects.mha",
        )
        for operation, mode, title, y in (
            ("erosion", "binary", "Erode the binary foreground", 0),
            ("dilation", "binary", "Dilate the binary foreground", 230),
            ("opening", "grayscale", "Open the grayscale volume", 460),
            ("closing", "grayscale", "Close the grayscale volume", 690),
        ):
            morph = add(
                "skimage.morphology_volume",
                operation,
                title,
                [345, y],
                operation=operation,
                input_mode=mode,
                mode="ignore",
            )
            morph.exposed_inputs = ["image"]
            preview = add(
                "sitk.to_opencv",
                f"slice_{operation}",
                "Inspect center slice",
                [700, y],
                slice_index=8,
            )
            graph.connect(source.id, "image", morph.id, "image")
            graph.connect(morph.id, "image", preview.id, "image")
        note = add("layout.comment", "credit", "Four volume morphology operations", [0, -140])
        note.node_size = "large"
        note.description = (
            "Original synthetic box by OpenCVDataflowGUI contributors (MIT). "
            "Binary erosion and dilation change the foreground size. "
            "Grayscale opening removes the isolated speck and closing fills the dim voxel."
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
