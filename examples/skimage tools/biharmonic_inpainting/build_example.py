"""Build an original 16-bit surface with two separately marked missing regions."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def fixture():
    y, x = np.indices((96, 128))
    clean = np.rint(
        12000
        + 43 * x
        + 29 * y
        + 850 * np.sin(x * 0.074) * np.cos(y * 0.052)
        + 250 * np.cos(x * 0.18 + y * 0.09)
    ).astype(np.uint16)
    disk = (x - 38) ** 2 + (y - 30) ** 2 <= 9**2
    stripe = (x >= 70) & (x < 108) & (y >= 56) & (y < 60)
    damaged = clean.copy()
    damaged[disk], damaged[stripe] = 0, 65535
    mask = (disk | stripe).astype(np.uint8) * 255
    return {"clean": clean, "damaged": damaged, "unknown": mask}


def build(output):
    assets = output / "assets"
    project = output / "biharmonic_inpainting.json"
    if assets.exists() or project.exists():
        raise FileExistsError("Choose an empty destination. Existing fixtures are preserved.")
    assets.mkdir(parents=True)
    for name, image in fixture().items():
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode {name} fixture")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.position, block.name = position, name
        return block

    try:
        for key, name, position in (
            ("clean", "Known reference", [360, -250]),
            ("damaged", "Damaged 16-bit surface", [0, 0]),
            ("unknown", "Unknown pixels", [0, 245]),
        ):
            add(
                "input.file",
                key,
                name,
                position,
                path=f"assets/{key}.png",
                path_base="project",
                color_format="gray",
                pixel_depth="unchanged",
            )
        for key, name, split, y in (
            ("combined", "Combined sparse solve", False, 0),
            ("split", "Separate region solves", True, 245),
        ):
            add(
                "skimage.inpaint_biharmonic",
                key,
                name,
                [360, y],
                mask_alignment="pixel_grid",
                split_into_regions=split,
            )
            graph.connect("damaged", "image", key, "image")
            graph.connect("unknown", "image", key, "mask")
        add("inspect.image_quality", "error", "Error over filled pixels", [720, 245], metric="mse")
        graph.connect("split", "image", "error", "image_a")
        graph.connect("split", "filled_mask", "error", "mask")
        graph.connect("clean", "image", "error", "image_b")
        comment = add("layout.comment", "credit", "Reconstruct a disk and a stripe", [0, -250])
        comment.node_size = "large"
        comment.description = (
            "Original 16-bit surface by OpenCVDataflowGUI contributors (MIT). "
            "A separately saved mask marks 405 damaged pixels. Compare the joint "
            "solve with split regions and measure the error against the clean reference."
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
