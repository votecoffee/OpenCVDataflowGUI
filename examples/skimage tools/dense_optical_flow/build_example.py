"""Build a subpixel translation fixture for two native optical-flow solvers."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "dense_optical_flow.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    noise = np.random.default_rng(63).integers(9000, 45000, (104, 144), dtype=np.uint16)
    reference = cv2.GaussianBlur(noise, (0, 0), 1.1)
    cv2.circle(reference, (55, 51), 15, 50000, 2)
    shift = np.float32([[1, 0, 2.25], [0, 1, -1.75]])
    moving = cv2.warpAffine(reference, shift, (144, 104), borderMode=cv2.BORDER_REFLECT_101)
    for name, image in (("reference", reference), ("moving", moving)):
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        for key, title, top in (
            ("reference", "Reference texture", 0),
            ("moving", "Texture shifted by subpixels", 285),
        ):
            add(
                "input.file",
                key,
                title,
                [0, top],
                path=f"assets/{key}.png",
                path_base="project",
                color_format="gray",
                pixel_depth="unchanged",
            )
        for name, kind, title, top in (
            ("tvl1", "skimage.optical_flow_tvl1", "TV-L1 displacement", -60),
            ("ilk", "skimage.optical_flow_ilk", "Iterative Lucas–Kanade displacement", 265),
        ):
            flow = add(kind, name, title, [375, top])
            flow.exposed_outputs = ["flow", "support", "visualization", "info"]
            warp = add("cv.warp_flow", name + "_warp", "Pull moving onto reference", [755, top])
            warp.exposed_inputs.extend(["target", "flow_support"])
            graph.connect("reference", "image", name, "reference")
            graph.connect("moving", "image", name, "moving")
            graph.connect("reference", "image", warp.id, "target")
            graph.connect("moving", "image", warp.id, "image")
            graph.connect(name, "flow", warp.id, "flow")
            graph.connect(name, "support", warp.id, "flow_support")
        comment = add("layout.comment", "credit", "Compare two subpixel flow estimates", [0, -290])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit fixture by OpenCVDataflowGUI contributors (MIT). "
            "The moving image is shifted 2.25 pixels right and 1.75 pixels up. "
            "Both fields sample the moving image on the reference grid."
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
