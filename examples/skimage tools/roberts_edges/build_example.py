"""Build a calibrated stepped field and compare image and volume Roberts responses."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "roberts_edges.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    z, y, x = np.mgrid[:15, :25, :37]
    signal = 200 + 13 * y + 16 * x + 81 * z
    signal[(x + y > 25) & (z >= 6)] += 1800
    native = sitk.GetImageFromArray(signal.astype(np.uint16))
    native.SetOrigin((-4.0, 12.0, 24.0))
    native.SetSpacing((0.4, 0.8, 1.6))
    native.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    native.SetMetaData("fixture", "synthetic stepped signal")
    sitk.WriteImage(native, str(assets / "stepped_field.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load calibrated stepped field",
            [0, 0],
            path="assets/stepped_field.mha",
        )
        source_xy = add(
            "sitk.to_opencv", "source_xy", "Extract center XY", [320, 0], axis="z", slice_index=7
        )
        planar = add("skimage.roberts", "planar", "Roberts on the extracted image", [650, 0])
        planar.exposed_inputs = ["image"]
        graph.connect(source.id, "image", source_xy.id, "image")
        graph.connect(source_xy.id, "image", planar.id, "image")
        for plane, axis, index, response, y in (
            ("xy", "z", 7, "magnitude", 250),
            ("xz", "y", 12, "negative_diagonal", 500),
        ):
            volume = add(
                "skimage.roberts_volume",
                plane,
                f"Roberts across {plane.upper()} planes",
                [320, y],
                plane=plane,
                response=response,
            )
            volume.exposed_inputs = ["image"]
            preview = add(
                "sitk.to_opencv",
                f"slice_{plane}",
                f"Review {plane.upper()} response",
                [650, y],
                axis=axis,
                slice_index=index,
            )
            graph.connect(source.id, "image", volume.id, "image")
            graph.connect(volume.id, "response", preview.id, "image")
        compare = add(
            "inspect.image_quality",
            "parity",
            "Check XY parity",
            [980, 100],
            metric="rmse",
            check_threshold=True,
            threshold=0.0,
        )
        compare.exposed_inputs = ["image_a", "image_b"]
        graph.connect(planar.id, "response", compare.id, "image_a")
        graph.connect("slice_xy", "image", compare.id, "image_b")
        note = add("layout.comment", "credit", "Compare Roberts on images and slices", [0, -265])
        note.node_size = "large"
        note.description = (
            "Original synthetic volume by OpenCVDataflowGUI contributors (MIT). "
            "The center XY slice gives identical results whether filtering occurs before "
            "or after slice extraction. The XZ branch shows the signed negative diagonal."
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
