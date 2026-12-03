"""Build one synthetic two-material fixture for three superpixel methods."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "superpixel_comparison.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    y, x = np.indices((96, 144))
    base = np.where((x >= 72)[..., None], [41000, 31000, 11500], [9800, 23300, 50500])
    texture = np.where(((x // 6 + y // 6) % 2)[..., None], 700, -700)
    noise = np.random.default_rng(9070).normal(0, 390, base.shape)
    shade = np.ones(x.shape)
    shade[(x - 36) ** 2 + (y - 45) ** 2 <= 12**2] = 0.51
    shade[(x - 108) ** 2 + (y - 57) ** 2 <= 9**2] = 0.63
    panel = np.rint(np.clip((base + texture + noise) * shade[..., None], 0, 65535)).astype(
        np.uint16
    )
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the synthetic panel")
    (assets / "panel.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        add(
            "input.file",
            "image",
            "Textured 16-bit panel",
            [0, 0],
            path="assets/panel.png",
            path_base="project",
            color_format="bgr",
            pixel_depth="unchanged",
        )
        add(
            "region.shape",
            "roi",
            "Editable shared region",
            [320, 0],
            shape="polygon",
            vertices=[[12, 12], [132, 12], [129, 84], [14, 83]],
        )
        add(
            "skimage.slic",
            "slic",
            "SLICO",
            [665, -210],
            n_segments=68,
            compactness=8.0,
            algorithm="slico",
        )
        add(
            "skimage.felzenszwalb",
            "felz",
            "Felzenszwalb",
            [665, 58],
            scale=110.0,
            sigma=0.65,
            min_size=26,
        )
        quick = add(
            "skimage.quickshift",
            "quick",
            "Quickshift",
            [665, 326],
            kernel_size=3,
            max_dist=7.5,
            sigma=0.35,
            ratio=0.65,
            return_tree=True,
        )
        quick.exposed_outputs += ["parents", "link_distances"]
        graph.connect("image", "image", "roi", "image")
        for key in ("slic", "felz", "quick"):
            graph.connect("image", "image", key, "image")
            graph.connect("roi", "region", key, "region")

        comment = add("layout.comment", "credit", "Compare three superpixel methods", [0, -281])
        comment.node_size = "large"
        comment.description = (
            "Original 16-bit panel by OpenCVDataflowGUI contributors (MIT). "
            "Compare labels and boundaries, and adjust the shared polygon to see how selection "
            "affects each result."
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
