"""Build original samples with shared deformation and different surface markings."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

SIZE = (176, 140)
DEFORMATION = np.float32([[1.018, 0.055, 8.0], [-0.014, 0.97, 7.0]])
OUTLINE = np.array(
    [[27, 24], [116, 24], [139, 41], [134, 100], [81, 112], [56, 108], [44, 89], [25, 75]],
    np.int32,
)


def fixtures():
    mask = np.zeros(SIZE[::-1], np.uint8)
    cv2.fillPoly(mask, [OUTLINE], 255)
    reference = np.where(mask != 0, 165, 15).astype(np.uint8)
    lookalike = reference.copy()
    cv2.rectangle(reference, (32, 50), (75, 67), 45, -1)
    cv2.circle(reference, (115, 82), 12, 215, -1)
    cv2.rectangle(lookalike, (32, 50), (75, 67), 237, -1)
    cv2.circle(lookalike, (115, 82), 12, 34, -1)
    return {
        "reference": reference,
        "correct": cv2.warpAffine(reference, DEFORMATION, SIZE, borderValue=15),
        "lookalike": cv2.warpAffine(lookalike, DEFORMATION, SIZE, borderValue=15),
    }


def build_graph(output, registry, sample_name):
    graph = Graph()

    def add(kind, key, title, pos, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, list(pos)
        return block

    try:
        note = add("layout.comment", "note", "Compare outline and surface markings", (20, -250))
        note.node_size = "large"
        note.description = (
            "Run Once. Both candidates undergo the same affine deformation. "
            "A dark stripe and light dot belong to the reference. Compare the geometry and "
            "appearance distances in Results. Original synthetic panel."
        )
        for role, filename, top in (("reference", "reference", 30), ("sample", sample_name, 380)):
            source = add(
                "input.file",
                role,
                f"{filename.title()} panel",
                (20, top),
                path=f"assets/{filename}.png",
                path_base="project",
                color_format="gray",
            )
            source.exposed_outputs = ("image",)
            threshold = add(
                "cv.threshold", f"{role}_mask", "Extract silhouette", (270, top), value=30.0
            )
            outline = add(
                "inspect.contours",
                f"{role}_outline",
                "Find outline",
                (510, top),
                expected_count=1,
            )
            outline.exposed_outputs = ("collection",)
            graph.connect(source.id, "image", threshold.id, "image")
            graph.connect(threshold.id, "image", outline.id, "image")
        compare = add(
            "inspect.shape_context_appearance",
            "compare",
            "Compare markings and outline",
            (775, 190),
            samples=48,
            appearance_weight=4.0,
            check_distance=True,
            maximum_distance=0.08,
        )
        final = add("inspect.final_judgment", "judgment", "Judge appearance", (1085, 250))
        final.exposed_inputs = ("value",)
        for name in ("reference", "sample"):
            graph.connect(f"{name}_outline", "collection", compare.id, name)
            graph.connect(name, "image", compare.id, f"{name}_image")
        graph.connect(compare.id, "distance", final.id, "value")
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise RuntimeError(checked["issues"])
        graph.save(output / f"{sample_name}_markings.json")
    finally:
        graph.close()


def build(output):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for name, image in fixtures().items():
        ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not ok:
            raise OSError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())
    registry = builtin_registry()
    for sample_name in ("correct", "lookalike"):
        build_graph(output, registry, sample_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
