"""Build a quadratic field and compare sample and physical Laplacian responses."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_laplacian.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    z, y, x = np.mgrid[-7:8, -10:11, -14:15]
    values = (2 * (0.5 * x) ** 2 + 3 * y**2 - (2 * z) ** 2).astype(np.float32)
    native = sitk.GetImageFromArray(values)
    native.SetOrigin((-4.0, 12.0, 24.0))
    native.SetSpacing((0.5, 1.0, 2.0))
    native.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    native.SetMetaData("fixture", "synthetic signed quadratic field")
    sitk.WriteImage(native, str(assets / "quadratic_field.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load calibrated quadratic field",
            [0, 0],
            path="assets/quadratic_field.mha",
        )
        for units, title, y_pos in (
            ("samples", "Laplacian in sample indices", 0),
            ("physical", "Laplacian in physical units", 250),
        ):
            laplace = add(
                "skimage.laplace_volume", units, title, [320, y_pos], derivative_units=units
            )
            laplace.exposed_inputs = ["image"]
            view = add(
                "sitk.to_opencv", f"slice_{units}", "Inspect center XY", [640, y_pos], slice_index=7
            )
            crop = add(
                "cv.crop",
                f"crop_{units}",
                "Crop the interior",
                [965, y_pos],
                x=1,
                y=1,
                width=27,
                height=19,
            )
            stats = add(
                "cv.image_statistics",
                f"stats_{units}",
                "Measure interior mean",
                [1290, y_pos],
                statistic="mean",
            )
            stats.exposed_inputs = ["image"]
            graph.connect(source.id, "image", laplace.id, "image")
            graph.connect(laplace.id, "response", view.id, "image")
            graph.connect(view.id, "image", crop.id, "image")
            graph.connect(crop.id, "image", stats.id, "image")
        note = add("layout.comment", "credit", "Compare Laplacian weights", [0, -265])
        note.node_size = "large"
        note.description = (
            "Original synthetic quadratic field by OpenCVDataflowGUI contributors (MIT). "
            "The native negative Laplacian is +1 in voxel indices and -8 in physical units. "
            "Both measurements exclude the boundary."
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
