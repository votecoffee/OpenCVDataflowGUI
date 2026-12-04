"""Build a volume with face, edge, and corner contacts for labeling."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_connected_components.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    values = np.zeros((11, 12, 36), np.uint8)
    values[3:7, 2:6, 2:6] = values[3:7, 2:6, 6:10] = 255
    values[3:7, 2:6, 12:16] = values[3:7, 6:10, 16:20] = 255
    values[2:5, 2:6, 24:28] = values[4:8, 6:10, 29:33] = 255
    values[5, 6, 28] = 255
    image = sitk.GetImageFromArray(values)
    image.SetOrigin((2.5, -8.0, 16.0))
    image.SetSpacing((0.4, 0.8, 1.6))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    image.SetMetaData("fixture", "synthetic face, edge, and corner contacts")
    sitk.WriteImage(image, str(assets / "contact_pairs.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load three contact pairs",
            [0, 220],
            path="assets/contact_pairs.mha",
        )
        for row, (neighbors, title) in enumerate(
            ((6, "Faces · 5 components"), (18, "Faces and edges · 4"), (26, "All contacts · 3"))
        ):
            y = 220 * row
            label = add(
                "skimage.label_volume",
                f"label_{neighbors}",
                title,
                [345, y],
                connectivity=neighbors,
            )
            label.exposed_inputs = ["image"]
            slice_block = add(
                "sitk.to_opencv",
                f"slice_{neighbors}",
                "Extract shared XY plane",
                [680, y],
                slice_index=4,
            )
            color = add(
                "skimage.label2rgb",
                f"color_{neighbors}",
                "Show component colors",
                [1015, y],
                palette="high_contrast",
            )
            color.exposed_inputs = ["labels"]
            graph.connect(source.id, "image", label.id, "image")
            graph.connect(label.id, "labels", slice_block.id, "image")
            graph.connect(slice_block.id, "image", color.id, "labels")
        note = add("layout.comment", "credit", "Face, edge, and corner contacts", [0, -135])
        note.node_size = "large"
        note.description = (
            "Original synthetic volume by OpenCVDataflowGUI contributors (MIT). "
            "The left pair touches by a face, the middle pair by edges, and the right "
            "pair at one corner across two slices. Compare the colors and component counts."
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
