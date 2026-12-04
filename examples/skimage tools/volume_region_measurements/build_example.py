"""Build a project that measures two calibrated cuboids."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_region_measurements.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    values = np.zeros((12, 14, 18), np.uint16)
    values[2:5, 3:7, 4:9] = 120
    values[6:10, 8:11, 11:14] = 210
    image = sitk.GetImageFromArray(values)
    image.SetOrigin((10.0, -6.0, 30.0))
    image.SetSpacing((0.5, 1.5, 2.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    image.SetMetaData("fixture", "synthetic cuboids on a rotated calibrated grid")
    sitk.WriteImage(image, str(assets / "calibrated_cuboids.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, block_id, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=block_id, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load calibrated cuboids",
            [0, 190],
            path="assets/calibrated_cuboids.mha",
        )
        labels = add("skimage.label_volume", "labels", "Label the two cuboids", [340, 0])
        labels.exposed_inputs = ["image"]
        measure = add(
            "skimage.region_properties_volume",
            "measure",
            "Measure both regions",
            [690, 190],
            units="mm",
        )
        measure.exposed_inputs = ["labels", "intensity_image"]
        graph.connect(source.id, "image", labels.id, "image")
        graph.connect(labels.id, "labels", measure.id, "labels")
        graph.connect(source.id, "image", measure.id, "intensity_image")
        for index, slice_index in enumerate((3, 8), 1):
            preview = add(
                "sitk.to_opencv",
                f"slice_{index}",
                f"Inspect label {index} plane",
                [1030, 210 * (index - 1)],
                slice_index=slice_index,
            )
            graph.connect(measure.id, "labels", preview.id, "image")
        note = add("layout.comment", "credit", "Calibrated volume measurements", [0, -120])
        note.node_size = "large"
        note.description = (
            "Synthetic cuboids by OpenCVDataflowGUI contributors (MIT). "
            "The Measurements output lists volumes of 90 and 54 mm³, plus physical "
            "centroids and inertia on the rotated grid."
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
