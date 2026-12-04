"""Generate bright and dark plateau pairs that touch at one corner."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "local_extrema.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    panel = np.full((76, 104), 30_000, np.uint16)
    panel[10:14, 14:20] = 40_000
    panel[14:18, 20:26] = 36_000
    panel[:3, 40:46] = 42_000
    panel[46:50, 14:20] = 15_000
    panel[50:54, 20:26] = 24_000
    panel[-3:, 46:52] = 12_000
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise ValueError("Could not encode the plateau chart")
    (assets / "plateaus.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "panel",
            "16-bit plateau chart",
            [0, 0],
            path="assets/plateaus.png",
            path_base="project",
            color_format="gray",
            pixel_depth="unchanged",
        )
        for method, column, title in (
            ("maxima", 330, "Bright plateaus"),
            ("minima", 680, "Dark plateaus"),
        ):
            for key, top, neighbors, borders in (
                ("include", -57, "4", True),
                ("interior", 222, "8", False),
            ):
                name = f"{method}_{key}"
                add(
                    f"skimage.local_{method}",
                    name,
                    f"{title}, {neighbors} neighbors",
                    [column, top],
                    connectivity=neighbors,
                    allow_borders=borders,
                    emit_points=True,
                )
                graph.connect("panel", "image", name, "image")
        comment = add("layout.comment", "credit", "Local plateaus and borders", [0, -260])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic chart by OpenCVDataflowGUI contributors (MIT). "
            "Each pair of interior plateaus meets at one corner. A third plateau meets the edge."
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
