"""Build a synthetic calibrated volume and a native blob detection project."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "volume_blobs.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    z, y, x = np.mgrid[:29, :35, :43]
    amplitudes = np.exp(-0.5 * ((x - 20) ** 2 + (y - 16) ** 2 + (z - 12) ** 2) / 9)
    volume = sitk.GetImageFromArray(np.rint(amplitudes * 60000).astype(np.uint16))
    volume.SetOrigin((10, 20, 30))
    volume.SetSpacing((0.4, 0.7, 1.8))
    volume.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    sitk.WriteImage(volume, str(assets / "gaussian.mha"), True)

    registry, graph = builtin_registry(), Graph()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.simpleitk",
            "volume",
            "Read calibrated volume",
            [0, 0],
            path="assets/gaussian.mha",
        )
        for key, top in (("log", -252), ("dog", 5)):
            add(
                "skimage.volume_blobs",
                key,
                f"Volume {key.upper()}",
                [350, top],
                method=f"blob_{key}",
                min_sigma=1,
                max_sigma=5,
                threshold=0.13,
                minimum_count=1,
            )
            graph.connect("volume", "image", key, "image")
        add("sitk.to_opencv", "slice", "Review the center slice", [350, 258], slice_index=12)
        graph.connect("volume", "image", "slice", "image")
        comment = add("layout.comment", "credit", "Locate a calibrated volume feature", [0, -300])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit Gaussian by OpenCVDataflowGUI contributors (MIT). "
            "The data uses a rotated frame and voxel spacings of 0.4, 0.7 and 1.8."
        )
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
