"""Build image patches with known signed curvature and compare determinant methods."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "hessian_determinant.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    panel = np.full((120, 220), 28000, dtype=np.uint16)
    y, x = np.mgrid[-34:35, -34:35]
    panel[26:95, 21:90] = 16000 + 4 * x**2 + 6 * y**2
    panel[26:95, 131:200] = 31000 + 4 * x**2 - 6 * y**2
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the curvature fixture")
    (assets / "curvature.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "curvature",
            "Bowl and saddle",
            [0, 0],
            path="assets/curvature.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        add("region.combine", "interiors", "Select both interiors", [632, 0])
        graph.connect("curvature", "image", "interiors", "image")
        for key, title, left, top, port in (
            ("bowl", "Bowl interior", 49, -135, "region_a"),
            ("saddle", "Saddle interior", 159, 135, "region_b"),
        ):
            add("region.shape", key, title, [317, top], rectangle=[left, 54, 13, 13])
            graph.connect("curvature", "image", key, "image")
            graph.connect(key, "region", "interiors", port)
        for method, title, top in (
            ("exact", "Finite-difference determinant", -30),
            ("approximate", "Box-filter determinant", 255),
        ):
            add("skimage.hessian_matrix_det", method, title, [950, top], method=method, sigma=4)
            graph.connect("curvature", "image", method, "image")
            graph.connect("interiors", "region", method, "region")
        comment = add("layout.comment", "credit", "Compare signed curvature", [0, -275])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit panel by OpenCVDataflowGUI contributors (MIT). "
            "The interior mask selects a positive bowl on the left and a saddle on the right."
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
