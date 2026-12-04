"""Build a project that compares closed and open calibrated label surfaces."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_mesh_surface_area.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    values = np.zeros((7, 9, 10), np.uint8)
    values[3, 4, 4] = 1
    values[2, 4, 0] = 2
    image = sitk.GetImageFromArray(values)
    image.SetOrigin((10.0, -6.0, 30.0))
    image.SetSpacing((0.5, 1.5, 2.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    image.SetMetaData("fixture", "synthetic interior and edge labels on a calibrated grid")
    sitk.WriteImage(image, str(assets / "surface_labels.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, block_id, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=block_id, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load two calibrated labels",
            [0, 220],
            path="assets/surface_labels.mha",
        )
        cases = (
            ("interior", "Extract interior label", 1, "require_interior"),
            ("padded", "Close edge label with padding", 2, "pad_background"),
            ("open", "Keep in-grid edge surface", 2, "open"),
        )
        for row, (key, title, label, boundary) in enumerate(cases):
            y = row * 220
            extract = add(
                "skimage.mesh_from_volume_label",
                key,
                title,
                [350, y],
                label=label,
                boundary=boundary,
                units="mm",
                frame="example_volume",
            )
            extract.exposed_inputs = ["labels"]
            area = add("skimage.mesh_surface_area", f"area_{key}", "Measure mesh area", [710, y])
            graph.connect(source.id, "image", extract.id, "labels")
            graph.connect(extract.id, "mesh", area.id, "mesh")
        note = add("layout.comment", "credit", "Measure three calibrated surfaces", [0, -125])
        note.node_size = "large"
        note.description = (
            "Original synthetic labels by OpenCVDataflowGUI contributors (MIT). "
            "The interior and padded edge surfaces measure 3.25 mm² each. "
            "The in-grid edge surface measures 1.625 mm²."
        )
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise ValueError(checked["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
