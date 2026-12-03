"""Generate the masked SLIC image or calibrated volume example."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import sitk_module


def _image_example(graph, add, assets):
    y, x = np.indices((90, 134))
    seam = (x >= 67).astype(np.uint8)
    colors = np.array([[9000, 21000, 51000], [43000, 30000, 10000]], float)
    noise = np.random.default_rng(184).normal(0, 450, (*x.shape, 3))
    panel = (colors[seam] + noise + 70 * (y[..., None] - 45)).clip(0, 65535).astype(np.uint16)
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the synthetic panel")
    (assets / "panel.png").write_bytes(png.tobytes())
    add(
        "input.file",
        "image",
        "Two-tone 16-bit panel",
        [0, 0],
        path="assets/panel.png",
        path_base="project",
        color_format="bgr",
        pixel_depth="unchanged",
    )
    add(
        "region.shape",
        "roi",
        "Editable panel region",
        [320, -95],
        shape="polygon",
        vertices=[[13, 18], [110, 9], [123, 77], [20, 80]],
    )
    add(
        "skimage.slic",
        "slic",
        "Fit superpixels inside region",
        [640, 20],
        n_segments=54,
        algorithm="slico",
        compactness=6.0,
    )
    add("inspect.measure_label_regions", "measure", "Measure superpixels", [990, 20])
    graph.connect("image", "image", "roi", "image")
    graph.connect("image", "image", "slic", "image")
    graph.connect("roi", "region", "slic", "region")
    graph.connect("slic", "labels", "measure", "labels")


def _volume_example(graph, add, assets):
    z, y, x = np.indices((16, 24, 34))
    materials = np.where(x >= 17, 47200, 9700)
    volume = (materials + np.random.default_rng(473).normal(0, 330, x.shape)).astype(np.uint16)
    mask = ((z - 8) / 7) ** 2 + ((y - 12) / 10) ** 2 + ((x - 17) / 15) ** 2 <= 1
    sitk = sitk_module()
    for name, samples in (("two_materials", volume), ("roi", mask.astype(np.uint8))):
        image = sitk.GetImageFromArray(samples)
        image.SetSpacing((0.65, 0.9, 1.8))
        image.SetOrigin((8.0, -5.0, 2.5))
        image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(image, str(assets / f"{name}.mha"), True)
    add(
        "input.simpleitk", "image", "Two-material volume", [0, -35], path="assets/two_materials.mha"
    )
    add("input.simpleitk", "roi", "Ellipsoid selection", [0, 190], path="assets/roi.mha")
    add(
        "skimage.slic_volume",
        "slic",
        "Fit with physical spacing",
        [330, 0],
        n_segments=32,
        compactness=0.057,
        mask_alignment="physical_grid",
    )
    add("sitk.to_opencv", "labels", "Center label slice", [660, -42], axis="y", slice_index=12)
    add(
        "sitk.to_opencv",
        "boundaries",
        "Center boundary slice",
        [660, 210],
        axis="y",
        slice_index=12,
    )
    graph.connect("image", "image", "slic", "image")
    graph.connect("roi", "image", "slic", "mask")
    graph.connect("slic", "labels", "labels", "image")
    graph.connect("slic", "boundaries", "boundaries", "image")


def build(output, *, volume=False):
    name = "slic_volume.json" if volume else "slic_superpixels.json"
    project, assets = output / name, output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        if volume:
            _volume_example(graph, add, assets)
        else:
            _image_example(graph, add, assets)
        comment = add("layout.comment", "credit", "Masked SLIC", [0, -275])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic data by OpenCVDataflowGUI contributors (MIT). "
            "The label grid is limited to the selected area and can feed region measurements."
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
    parser.add_argument("--volume", action="store_true")
    args = parser.parse_args()
    build(args.output, volume=args.volume)
