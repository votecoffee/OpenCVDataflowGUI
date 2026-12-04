"""Build the stain separation example from scikit-image's CMMI sample."""

import argparse
from pathlib import Path

import cv2
from skimage import data

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project, assets = output / "stain_separation.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    rgb = data.immunohistochemistry()
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Could not encode the CMMI microscopy image")
    (assets / "immunohistochemistry.png").write_bytes(encoded.tobytes())

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.file",
            "specimen",
            "Load CMMI microscopy image",
            [0, 0],
            path="assets/immunohistochemistry.png",
            path_base="project",
            pixel_depth="uint8",
            color_format="bgr",
        )
        separate = add(
            "skimage.separate_stains", "separate", "Separate HDX stains", [320, 235], matrix="hdx"
        )
        separate.exposed_inputs = ["image"]
        combine = add("skimage.combine_stains", "combine", "Reconstruct from HDX", [660, 235])
        check = add(
            "inspect.image_quality",
            "error",
            "Check round-trip RMSE",
            [1000, 0],
            metric="rmse",
            check_threshold=True,
            threshold=2.1,
        )
        check.exposed_inputs = ["image_a", "image_b"]
        graph.connect(source.id, "image", separate.id, "image")
        for index in range(3):
            port = f"channel_{index}"
            graph.connect(separate.id, port, combine.id, port)
        graph.connect(source.id, "image", check.id, "image_a")
        graph.connect(combine.id, "image", check.id, "image_b")
        credit = add("layout.comment", "credit", "Microscopy image attribution", [0, -275])
        credit.node_size = "large"
        credit.description = (
            "Center for Microscopy and Molecular Imaging (CMMI) via "
            "scikit-image's immunohistochemistry sample. No known copyright restrictions. "
            "https://scikit-image.org/docs/0.26.x/api/skimage.data.html"
            "#skimage.data.immunohistochemistry"
        )
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
