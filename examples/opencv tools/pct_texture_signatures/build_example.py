"""Generate original synthetic fixtures for seeded PCT texture comparisons."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def make_images():
    rng = np.random.default_rng(10)
    coarse = rng.integers(75, 156, (112, 144, 3), dtype=np.uint8)
    reference = cv2.GaussianBlur(coarse, (5, 5), 1.3).astype(np.int16) + [25, 1, -15]
    y, x = np.indices(reference.shape[:2])
    pattern = ((x // 2 + y // 2) % 2 * 2 - 1) * 45
    normal = reference + rng.integers(-2, 3, reference.shape)
    defect = reference + pattern[..., None]
    return {
        name: image.clip(0, 255).astype(np.uint8)
        for name, image in (("reference", reference), ("normal", normal), ("defect", defect))
    }


def build(output):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for name, image in make_images().items():
        ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not ok:
            raise OSError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(png.tobytes())

    registry = builtin_registry()
    for name in ("normal", "defect"):
        graph = Graph()

        def add(kind, key, title, position, **parameters):
            block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
            block.name, block.position = title, list(position)
            return block

        try:
            note = add("layout.comment", "note", "Compare PCT texture signatures", (25, -260))
            note.node_size = "large"
            note.description = (
                "Run Once and open a PCT block's Results tab. The two patches use the same "
                "seed and feature settings. The normal patch has mild noise. The defect "
                "has added fine contrast. A distance above 0.5 fails. Original MIT fixtures."
            )
            for role, label, y in (("reference", "reference", 25), ("sample", name, 450)):
                source = add(
                    "input.file",
                    role,
                    f"{label.title()} surface",
                    (25, y),
                    path=f"assets/{label}.png",
                    path_base="project",
                    color_format="bgr",
                )
                region = add(
                    "region.shape",
                    f"{role}_region",
                    f"{role.title()} patch",
                    (280, y - 75),
                    shape="rectangle",
                    rectangle=[16, 14, 112, 84],
                )
                block = add(
                    "inspect.pct_signature",
                    f"{role}_pct",
                    f"{role.title()} signature",
                    (560, y),
                    sample_count=640,
                    seed=91,
                    initial_seeds=48,
                    grayscale_bits=5,
                    feature_weights=[0.4, 0.4, 1.0, 1.0, 1.0, 3.0, 2.0],
                )
                source.exposed_outputs = ("image",)
                region.exposed_outputs = ("region",)
                block.exposed_inputs = ("image", "region")
                block.exposed_outputs = ("image", "signature", "count")
                graph.connect(source.id, "image", region.id, "image")
                graph.connect(source.id, "image", block.id, "image")
                graph.connect(region.id, "region", block.id, "region")

            compare = add(
                "inspect.pct_sqfd",
                "compare",
                "Compare texture",
                (845, 220),
                check_distance=True,
                maximum_distance=0.5,
            )
            final = add("inspect.final_judgment", "judgment", "Judge surface", (1125, 220))
            final.exposed_inputs = ("value",)
            graph.connect("reference_pct", "signature", compare.id, "reference")
            graph.connect("sample_pct", "signature", compare.id, "sample")
            graph.connect(compare.id, "distance", final.id, "value")

            checked = validate_graph(graph)
            if not checked["valid"]:
                raise RuntimeError(checked["issues"])
            graph.save(output / f"{name}_texture.json")
        finally:
            graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
