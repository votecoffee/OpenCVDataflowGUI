"""Generate anisotropic scalar intensity, marker, and truth volumes."""

import argparse
from pathlib import Path

import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import sitk_module


def build(output):
    assets = output / "assets"
    project = output / "random_walker_volume.json"
    if assets.exists() or project.exists():
        raise FileExistsError("Choose an empty destination. Existing fixtures are preserved.")
    assets.mkdir(parents=True)
    z, y, x = np.indices((12, 22, 28))
    truth = ((x - 14) / 8) ** 2 + ((y - 11) / 6) ** 2 + ((z - 6) / 4.2) ** 2 <= 1
    noisy = 0.24 + 0.23 * truth + np.random.default_rng(12301).normal(0, 0.032, truth.shape)
    volume = np.rint(np.clip(noisy, 0, 1) * 65535).astype(np.uint16)
    markers = np.zeros(volume.shape, np.int16)
    markers[[0, -1], :, :] = 17
    markers[:, [0, -1], :] = 17
    markers[:, :, [0, -1]] = 17
    markers[5:8, 9:14, 12:17] = 700
    sitk = sitk_module()
    for name, pixels in (
        ("noisy", volume),
        ("markers", markers),
        ("truth", np.where(truth, 700, 17).astype(np.int16)),
    ):
        image = sitk.GetImageFromArray(pixels)
        image.SetSpacing((0.5, 0.8, 1.5))
        image.SetOrigin((11.0, -4.0, 2.5))
        image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(image, str(assets / f"{name}.mha"), True)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.position, block.name = position, name
        return block

    try:
        for key, name, position in (
            ("noisy", "Noisy volume", [0, 0]),
            ("markers", "Aligned sparse markers", [0, 225]),
            ("truth", "Known ellipsoid labels", [340, 270]),
        ):
            add("input.simpleitk", key, name, position, path=f"assets/{key}.mha")
        add(
            "skimage.random_walker_volume",
            "walk",
            "Segment calibrated volume",
            [340, 25],
            beta=180.0,
            mode="bf",
            marker_alignment="physical_grid",
            probabilities=True,
        )
        add(
            "sitk.to_opencv",
            "slice",
            "Review center label slice",
            [690, -30],
            axis="z",
            slice_index=6,
        )
        add(
            "sitk.label_overlap",
            "score",
            "Measure ellipsoid overlap",
            [690, 240],
            label=700,
            minimum_dice=0.99,
        )
        comment = add("layout.comment", "credit", "Anisotropic random walker", [0, -245])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic volumes by OpenCVDataflowGUI contributors (MIT). "
            "The ellipsoid reference has 825 voxels. The solver uses the stored "
            "physical spacing and preserves the complete voxel grid."
        )
        graph.connect("noisy", "image", "walk", "image")
        graph.connect("markers", "image", "walk", "markers")
        graph.connect("walk", "labels", "slice", "image")
        graph.connect("walk", "labels", "score", "image")
        graph.connect("truth", "image", "score", "reference")
        check = validate_graph(graph)
        if not check["valid"]:
            raise ValueError(check["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
