"""Create a floating-point wrapped phase ramp and an editable shadow region."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project = output / "phase_unwrap.json"
    assets = output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    y, x = np.mgrid[:72, :112]
    phase = -7 + 0.31 * x + 0.08 * y + 0.6 * np.sin(y / 12)
    wrapped = ((phase + np.pi) % (2 * np.pi) - np.pi).astype(np.float32)
    ok, tiff = cv2.imencode(".tiff", wrapped)
    if not ok:
        raise ValueError("Could not encode wrapped phase")
    (assets / "wrapped.tiff").write_bytes(tiff.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        source = add(
            "input.file",
            "wrapped",
            "Wrapped phase in radians",
            [0, 0],
            path="assets/wrapped.tiff",
            path_base="project",
            pixel_depth="unchanged",
            color_format="gray",
        )
        shadow = add(
            "region.shape",
            "shadow",
            "Exclude circular shadow",
            [270, 220],
            shape="circle",
            center=[57, 35],
            radius=12,
            invert=True,
        )
        unwrap = add("skimage.unwrap_phase", "unwrap", "Recover phase across wraps", [555, 0])
        unwrap.exposed_inputs = ["wrapped_phase", "region"]
        graph.connect(source.id, "image", shadow.id, "image")
        graph.connect(source.id, "image", unwrap.id, "wrapped_phase")
        graph.connect(shadow.id, "region", unwrap.id, "region")
        comment = add("layout.comment", "credit", "Synthetic phase ramp", [0, -250])
        comment.node_size = "large"
        comment.description = (
            "Original fixture by OpenCVDataflowGUI contributors (MIT). "
            "A smooth phase crosses several full turns. An editable circular shadow "
            "excludes unreliable samples before spatial unwrapping."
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
