"""Build an anisotropic impulse and compare two Gaussian scale conventions."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "calibrated_volume_gaussian.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    samples = np.zeros((17, 33, 49), np.uint16)
    samples[8, 16, 24] = 60_000
    native = sitk.GetImageFromArray(samples)
    native.SetOrigin((10.0, -4.0, 25.0))
    native.SetSpacing((0.5, 1.0, 2.0))
    native.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    native.SetMetaData("fixture", "synthetic Gaussian volume impulse")
    sitk.WriteImage(native, str(assets / "anisotropic_impulse.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load calibrated impulse",
            [0, 0],
            path="assets/anisotropic_impulse.mha",
        )
        for mode, title, y in (
            ("physical", "Blur by 2 physical units", 0),
            ("voxels", "Blur by 2 voxels", 250),
        ):
            blur = add(
                "skimage.gaussian_volume", mode, title, [350, y], sigma=2.0, sigma_units=mode
            )
            blur.exposed_inputs = ["image"]
            preview = add(
                "sitk.to_opencv", f"slice_{mode}", "Review center slice", [705, y], slice_index=8
            )
            graph.connect(source.id, "image", blur.id, "image")
            graph.connect(blur.id, "image", preview.id, "image")
        note = add("layout.comment", "credit", "Compare Gaussian scale units", [0, -265])
        note.node_size = "large"
        note.description = (
            "Original synthetic calibrated impulse by OpenCVDataflowGUI contributors (MIT). "
            "The source spacing is 0.5, 1, and 2 physical units in X, Y, Z. Compare the "
            "slices and the effective sigma on each Info connector."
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
