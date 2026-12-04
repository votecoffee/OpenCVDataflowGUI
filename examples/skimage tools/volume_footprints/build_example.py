"""Build a graph that shows the support of four 3D footprints."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_footprints.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    voxels = np.zeros((13, 15, 17), np.uint8)
    voxels[6, 7, 8] = 255
    image = sitk.GetImageFromArray(voxels)
    image.SetOrigin((2.5, -8.0, 16.0))
    image.SetSpacing((0.4, 0.8, 1.6))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    image.SetMetaData("fixture", "synthetic center impulse")
    sitk.WriteImage(image, str(assets / "center_impulse.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.simpleitk",
            "source",
            "Load one bright voxel",
            [0, 275],
            path="assets/center_impulse.mha",
        )
        cases = (
            ("strict_ball", "Strict ball · 123", {"footprint": "ball", "radius": 3}),
            (
                "ball_sequence",
                "Ball sequence · 171",
                {
                    "footprint": "ball",
                    "radius": 3,
                    "decomposition": "sequence",
                },
            ),
            ("octahedron", "Octahedron rank max · 25", {"footprint": "octahedron", "radius": 2}),
            (
                "cuboid",
                "Separable cuboid · 105",
                {
                    "footprint": "cuboid",
                    "size_xyz": [7, 3, 5],
                    "decomposition": "separable",
                },
            ),
        )
        for row, (key, title, parameters) in enumerate(cases):
            position = [355, 210 * row]
            if key == "octahedron":
                block = add(
                    "skimage.rank_volume", key, title, position, operation="maximum", **parameters
                )
            else:
                block = add(
                    "skimage.morphology_volume",
                    key,
                    title,
                    position,
                    operation="dilation",
                    input_mode="binary",
                    mode="ignore",
                    **parameters,
                )
            block.exposed_inputs = ["image"]
            graph.connect(source.id, "image", block.id, "image")
            preview = add(
                "sitk.to_opencv",
                f"slice_{key}",
                "View center slice",
                [725, 210 * row],
                slice_index=6,
            )
            graph.connect(block.id, "image", preview.id, "image")
        note = add("layout.comment", "credit", "Compare four 3D footprints", [0, -135])
        note.node_size = "large"
        note.description = (
            "Original synthetic volume by OpenCVDataflowGUI contributors (MIT). "
            "Dilation and a local maximum spread one bright voxel to reveal each footprint. "
            "Open the Info output for the voxel count and effective decomposition."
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
