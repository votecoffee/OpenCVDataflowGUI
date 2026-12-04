"""Build a 16-bit inspection panel and compare four native ridge filters."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "ridge_comparison.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    y, x = np.ogrid[:108, :184]
    narrow = np.exp(-0.5 * ((x - 32) / 0.9) ** 2)
    wide = np.exp(-0.5 * ((x - 82) / 3.3) ** 2)
    bend = 134 + 10 * np.sin(y * np.pi / 58)
    bright = np.exp(-0.5 * ((x - bend) / 1.3) ** 2)
    panel = np.rint(28000 - 11500 * narrow - 11500 * wide + 11500 * bright).astype(np.uint16)
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the ridge fixture")
    (assets / "panel.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "panel",
            "16-bit panel",
            [0, 0],
            path="assets/panel.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        for key, kind, title, top, extra in (
            ("frangi", "skimage.frangi", "Frangi vesselness", -312, {}),
            ("meijering", "skimage.meijering", "Meijering curvilinear response", -84, {}),
            ("sato", "inspect.multiscale_ridges", "Sato strength and scale", 144, {}),
            ("hessian", "skimage.hessian", "Hybrid Hessian convention", 372, {"gamma": 1200.0}),
        ):
            add(kind, key, title, [390, top], sigmas=[1, 2, 4], polarity="dark", **extra)
            graph.connect("panel", "image", key, "image")
        comment = add("layout.comment", "credit", "Compare ridge responses", [0, -320])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit image by OpenCVDataflowGUI contributors (MIT). "
            "Two straight dark ridges of equal contrast have different widths. "
            "A bright curved ridge provides an opposite-polarity feature."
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
