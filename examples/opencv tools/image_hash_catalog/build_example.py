"""Create original image sets and runnable image-hash catalog projects."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.classifier_common import canonical_json
from opencv_dataflow.core import Graph

SIZE = (148, 182)
REFERENCE_NAMES = ("bracket.png", "valve.png", "flange.png")
CONFIGURATIONS = {
    "average": {"method": "average"},
    "perceptual": {"method": "perceptual"},
    "block_mean_0": {"method": "block_mean", "block_mode": "0"},
    "block_mean_1": {"method": "block_mean", "block_mode": "1"},
    "marr_hildreth": {"method": "marr_hildreth"},
    "color_moment": {"method": "color_moment"},
    "radial_variance": {"method": "radial_variance"},
}
THRESHOLDS = {
    "maximum_hamming_distance": 4,
    "maximum_color_distance": 3.0,
    "minimum_radial_similarity": 0.95,
}


def panel(seed, palette):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 180, (*SIZE, 3), np.uint8)
    base = cv2.GaussianBlur(noise, (7, 7), 1.5)
    y, x = np.indices(SIZE)
    if seed == 12:
        texture = 18 * np.sin(x / 11 + y / 33)
        image = np.uint8(np.clip(base * 0.55 + [25, 60, 100] + texture[..., None], 0, 255))
        cv2.circle(image, (50, 42), 26, palette[0], -1)
        cv2.rectangle(image, (85, 84), (157, 127), palette[1], -1)
        cv2.line(image, (32, 125), (140, 38), palette[2], 9)
    elif seed == 33:
        texture = 22 * np.cos(x / 7 - y / 9)
        image = np.uint8(np.clip(base * 0.55 + [100, 25, 58] + texture[..., None], 0, 255))
        cv2.rectangle(image, (8, 52), (167, 101), palette[0], -1)
        cv2.circle(image, (102, 70), 27, palette[1], -1)
        cv2.line(image, (16, 10), (140, 122), palette[2], 11)
    else:
        texture = 25 * np.sin(y / 6)
        image = np.uint8(np.clip(base * 0.52 + [74, 45, 17] + texture[..., None], 0, 255))
        cv2.ellipse(image, (100, 76), (56, 34), -18, 0, 360, palette[0], -1)
        cv2.rectangle(image, (18, 18), (50, 129), palette[1], -1)
        cv2.line(image, (27, 71), (164, 66), palette[2], 10)
    return image


def files_and_catalogs(output, registry):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    references = (
        panel(12, ((42, 155, 248), (205, 82, 40), (124, 205, 47))),
        panel(33, ((220, 70, 60), (39, 235, 208), (88, 47, 212))),
        panel(57, ((80, 188, 232), (222, 169, 36), (62, 68, 230))),
    )
    y, x = np.indices(SIZE)
    grid = ((x // 19 + y // 28) % 2)[..., None]
    unknown = np.uint8(np.where(grid, [235, 237, 24], [28, 37, 167]))
    cv2.rectangle(unknown, (54, 83), (117, 133), (145, 40, 202), -1)
    for filename, image in (
        *zip(REFERENCE_NAMES, references, strict=True),
        ("foreign.png", unknown),
    ):
        ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not ok:
            raise OSError(f"Could not encode {filename}")
        (assets / filename).write_bytes(data.tobytes())
    ok, data = cv2.imencode(".jpg", references[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("Could not encode bracket JPEG")
    (assets / "bracket-query.jpg").write_bytes(data.tobytes())

    for name, settings in CONFIGURATIONS.items():
        block = registry.create("cv.image_hash", parameters=settings)
        builder = registry.create(
            "inspect.build_image_hash_catalog",
            parameters={"image_ids": list(REFERENCE_NAMES)},
        )
        try:
            hashes = []
            for image in references:
                result = block.execute({"image": image})
                if not result or not result.passed:
                    raise RuntimeError(block.error)
                hashes.append(result.outputs["hash"])
            built = builder.execute({"hashes": hashes})
            if not built or not built.passed:
                raise RuntimeError(builder.error)
            (assets / f"{name}-catalog.json").write_text(
                canonical_json(built.outputs["catalog"]) + "\n",
                encoding="utf-8",
            )
        finally:
            block.close()
            builder.close()


def add_block(graph, registry, kind, key, title, pos, **parameters):
    block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
    block.name, block.position = title, list(pos)
    return block


def save_checked(graph, path):
    checked = validate_graph(graph)
    if not checked["valid"]:
        raise RuntimeError(checked["issues"])
    graph.save(path)


def build_search(output, registry, method, reject=False):
    graph = Graph()
    try:
        filename = "foreign.png" if reject else "bracket-query.jpg"
        note = add_block(
            graph,
            registry,
            "layout.comment",
            "note",
            "Search a pinned image hash catalog",
            (25, -240),
        )
        note.node_size = "large"
        note.description = (
            "Run Once. Compare the query against three saved reference hashes. "
            "Review ranking and the threshold in Results. Original synthetic images."
        )
        source = add_block(
            graph,
            registry,
            "input.file",
            "query",
            "Query panel",
            (25, 45),
            path=f"assets/{filename}",
            path_base="project",
            color_format="bgr",
        )
        source.exposed_outputs = ("image",)
        hasher = add_block(
            graph,
            registry,
            "cv.image_hash",
            "hash",
            "Hash the query",
            (280, 45),
            **CONFIGURATIONS[method],
        )
        loader = add_block(
            graph,
            registry,
            "inspect.load_image_hash_catalog",
            "load",
            "Load saved hashes",
            (280, 265),
            path=f"assets/{method}-catalog.json",
        )
        search = add_block(
            graph,
            registry,
            "inspect.search_image_hash_catalog",
            "search",
            "Find nearest image",
            (550, 145),
            check_threshold=True,
            top_k=3,
            **THRESHOLDS,
        )
        search.exposed_outputs = ("image", "image_id", "count", "results")
        final = add_block(
            graph,
            registry,
            "inspect.final_judgment",
            "judgment",
            "Judge image match",
            (850, 180),
        )
        final.exposed_inputs = ("value",)
        graph.connect(source.id, "image", hasher.id, "image")
        graph.connect(source.id, "image", search.id, "image")
        graph.connect(hasher.id, "hash", search.id, "query")
        graph.connect(loader.id, "catalog", search.id, "catalog")
        graph.connect(search.id, "count", final.id, "value")
        save_checked(graph, output / ("reject_foreign.json" if reject else f"search_{method}.json"))
    finally:
        graph.close()


def build_catalog_project(output, registry):
    graph = Graph()
    try:
        note = add_block(
            graph,
            registry,
            "layout.comment",
            "note",
            "Build a perceptual hash catalog",
            (20, -235),
        )
        note.node_size = "large"
        note.description = (
            "Select Run All to process the three reference images. Batch emits a group once, "
            "then the writer saves built-image-hashes.json. Choose a new path for another run."
        )
        source = add_block(
            graph,
            registry,
            "input.file",
            "source",
            "Reference files",
            (20, 30),
            source_mode="files",
            paths=[f"assets/{name}" for name in REFERENCE_NAMES],
            path_base="project",
            color_format="bgr",
        )
        source.exposed_outputs = ("image",)
        compute = add_block(graph, registry, "cv.image_hash", "hash", "Hash", (270, 30))
        batch = add_block(
            graph, registry, "flow.batch", "batch", "Group three hashes", (510, 30), size=3
        )
        build = add_block(
            graph,
            registry,
            "inspect.build_image_hash_catalog",
            "build",
            "Build catalog",
            (760, 30),
        )
        save = add_block(
            graph,
            registry,
            "output.save_image_hash_catalog",
            "save",
            "Save a new file",
            (1015, 30),
            path="built-image-hashes.json",
        )
        graph.connect(source.id, "image", compute.id, "image")
        graph.connect(compute.id, "hash", batch.id, "item_1")
        graph.connect(batch.id, "group", build.id, "hashes")
        graph.connect(build.id, "catalog", save.id, "catalog")
        save_checked(graph, output / "build_perceptual.json")
    finally:
        graph.close()


def build(output):
    registry = builtin_registry()
    files_and_catalogs(output, registry)
    for method in ("perceptual", "color_moment", "radial_variance"):
        build_search(output, registry, method)
    build_search(output, registry, "perceptual", reject=True)
    build_catalog_project(output, registry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
