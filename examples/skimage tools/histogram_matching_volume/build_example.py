"""Build signed calibration volumes and a histogram matching graph."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "histogram_matching_volume.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    z, y, x = np.mgrid[:9, :12, :18]
    levels = 31 * z + 5 * y + x
    source = sitk.GetImageFromArray((levels - 400).astype(np.int16))
    source.SetOrigin((10, 20, 30))
    source.SetSpacing((0.4, 0.7, 1.8))
    source.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    source.SetMetaData("fixture", "synthetic histogram matching source")
    reference = sitk.GetImageFromArray((2 * levels - 900).transpose(2, 1, 0).astype(np.int16))
    reference.SetSpacing((1.0, 1.0, 2.0))
    for key, image in (("source", source), ("reference", reference)):
        sitk.WriteImage(image, str(assets / f"{key}.mha"), True)

    registry, graph = builtin_registry(), Graph()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        for key, title, y in (
            ("source", "Load rotated source grid", 0),
            ("reference", "Load reference distribution", 250),
        ):
            add("input.simpleitk", key, title, [0, y], path=f"assets/{key}.mha")
        match = add(
            "skimage.match_histograms_volume", "match", "Match signed voxel intensities", [345, 0]
        )
        match.exposed_inputs = ["image", "reference"]
        preview = add(
            "sitk.to_opencv", "preview", "Review the matched slice", [690, 0], slice_index=4
        )
        graph.connect("source", "image", match.id, "image")
        graph.connect("reference", "image", match.id, "reference")
        graph.connect(match.id, "image", preview.id, "image")
        note = add(
            "layout.comment", "credit", "Histogram matching on a physical volume grid", [0, -275]
        )
        note.node_size = "large"
        note.description = (
            "Original synthetic volumes by OpenCVDataflowGUI contributors (MIT). "
            "The source uses a rotated coordinate frame with anisotropic voxel spacing. "
            "The final slice is on that source grid."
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
