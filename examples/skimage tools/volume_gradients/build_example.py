"""Build a calibrated stepped ramp and verify directional edge operators by inspection."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_gradients.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    z, y, x = np.mgrid[:13, :17, :21]
    values = (100 + np.maximum(0, x - 8) - 3.75 * y + 8 * z).astype(np.float32)
    native = sitk.GetImageFromArray(values)
    native.SetOrigin((10.0, -4.0, 25.0))
    native.SetSpacing((0.5, 1.25, 2.0))
    native.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    native.SetMetaData("fixture", "synthetic 3D stepped ramp")
    sitk.WriteImage(native, str(assets / "stepped_ramp.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load stepped calibration ramp",
            [0, 0],
            path="assets/stepped_ramp.mha",
        )
        for method, response, title, y in (
            ("sobel", "magnitude", "Sobel physical magnitude", 0),
            ("scharr", "x", "Scharr signed X", 255),
            ("prewitt", "y", "Prewitt signed Y", 510),
        ):
            gradient = add(
                "skimage.gradient_volume",
                method,
                title,
                [345, y],
                method=method,
                response=response,
                derivative_units="physical",
            )
            gradient.exposed_inputs = ["image"]
            if method == "sobel":
                gradient.exposed_outputs += ["dx", "dy", "dz"]
            preview = add(
                "sitk.to_opencv",
                f"slice_{method}",
                "Review center slice",
                [700, y],
                slice_index=6,
            )
            graph.connect(source.id, "image", gradient.id, "image")
            graph.connect(gradient.id, "response", preview.id, "image")
        note = add("layout.comment", "credit", "Inspect slopes in physical units", [0, -270])
        note.node_size = "large"
        note.description = (
            "Original synthetic 3D ramp by OpenCVDataflowGUI contributors (MIT). "
            "The X slope is zero on the left and 2 on the right. The Y and Z slopes "
            "are -3 and 4 physical intensity units per unit distance."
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
