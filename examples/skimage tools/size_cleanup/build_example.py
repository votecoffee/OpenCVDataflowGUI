"""Generate the binary plate and the connectivity comparison project."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "size_cleanup.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    plate = np.zeros((80, 110), np.uint8)
    plate[21:70, 20:89] = 255
    for y, x in ((5, 9), (5, 31), (7, 33)):
        plate[y : y + 2, x : x + 2] = 255
    plate[6:8, 59:62] = 255
    for y, x in ((30, 30), (42, 50), (44, 52)):
        plate[y : y + 2, x : x + 2] = 0
    plate[55:58, 69:72] = 0
    plate[21:24, 76:78] = 0
    ok, png = cv2.imencode(".png", plate)
    if not ok:
        raise ValueError("Could not encode the plate")
    (assets / "plate.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        add(
            "input.file",
            "plate",
            "Binary plate with spots and holes",
            [0, 0],
            path="assets/plate.png",
            path_base="project",
            color_format="gray",
            pixel_depth="uint8",
        )
        for connectivity, top in (("4", -55), ("8", 215)):
            objects, holes = f"objects_{connectivity}", f"holes_{connectivity}"
            add(
                "skimage.remove_small_objects",
                objects,
                f"Remove with {connectivity} neighbors",
                [320, top],
                connectivity=connectivity,
                max_size=4,
            )
            add(
                "skimage.remove_small_holes",
                holes,
                f"Fill with {connectivity} neighbors",
                [648, top],
                connectivity=connectivity,
                max_size=4,
            )
            graph.connect("plate", "image", objects, "image")
            graph.connect(objects, "mask", holes, "image")
        comment = add("layout.comment", "credit", "Compare a four-pixel cutoff", [0, -267])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic mask by OpenCVDataflowGUI contributors (MIT). "
            "Each 2×2 square qualifies independently. Diagonal pairs form a larger "
            "component in the 8-neighbor branch."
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
