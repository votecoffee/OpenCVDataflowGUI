"""Build a 16-bit similarity fixture for the scikit-image log-polar backend."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "logpolar_similarity.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    image = np.zeros((192, 192), dtype=np.uint16)
    cv2.rectangle(image, (48, 48), (115, 134), 42000, -1)
    cv2.circle(image, (128, 72), 19, 59500, -1)
    cv2.circle(image, (72, 84), 11, 0, -1)
    cv2.rectangle(image, (86, 106), (105, 125), 6000, -1)
    image += np.random.default_rng(79).integers(0, 5000, image.shape, dtype=np.uint16) * (image > 0)
    reference = cv2.GaussianBlur(image, (3, 3), 0.5)
    forward = cv2.getRotationMatrix2D((95.5, 95.5), 145, 0.93)
    forward[:, 2] += [-3, 6]
    moving = cv2.warpAffine(reference, forward, (192, 192))
    for name, samples in (("reference", reference), ("moving", moving)):
        ok, png = cv2.imencode(".png", samples)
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
            ("reference", "Reference shape", 0),
            ("moving", "Rotated and scaled shape", 255),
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
        add(
            "inspect.logpolar_registration",
            "register",
            "Verify the scikit-image proposal",
            [365, 0],
            polar_backend="scikit-image",
        )
        graph.connect("reference", "image", "register", "reference")
        graph.connect("moving", "image", "register", "image")
        comment = add("layout.comment", "credit", "Recover rotation and scale", [0, -285])
        comment.node_size = "large"
        comment.description = (
            "Original synthetic 16-bit fixtures by OpenCVDataflowGUI contributors (MIT). "
            "The forward warp uses 145 degrees, scale 0.93, and offset (-3, 6). "
            "The scikit-image log-polar proposal is verified in image space."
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
