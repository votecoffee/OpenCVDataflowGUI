"""Build a small microscopy project using published BBBC039v1 archives."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

MODEL_SHA256 = "0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667"


def read_member(archive, name):
    with ZipFile(archive) as source:
        return source.read(name)


def write_fixtures(archives, assets):
    split = read_member(archives / "bbbc-metadata.zip", "metadata/test.txt").decode().splitlines()
    field = Path(next(line.strip() for line in split if line.strip())).stem
    image_member, mask_member = f"images/{field}.tif", f"masks/{field}.png"
    image_raw = read_member(archives / "bbbc-images.zip", image_member)
    mask_raw = read_member(archives / "bbbc-masks.zip", mask_member)
    image = cv2.imdecode(np.frombuffer(image_raw, np.uint8), cv2.IMREAD_UNCHANGED)
    mask = cv2.imdecode(np.frombuffer(mask_raw, np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape
    side = 224
    left, top = (width - side) // 2, (height - side) // 2
    region = np.s_[top : top + side, left : left + side]
    samples, colors = image[region], mask[region]

    truth = np.zeros(samples.shape, dtype=np.uint16)
    offset = 0
    for color in np.unique(colors.reshape(-1, 3), axis=0):
        if not color.any():
            continue
        selected = np.all(colors == color, axis=2)
        n, layers = cv2.connectedComponents(selected.astype(np.uint8), connectivity=4)
        truth[selected] = layers[selected] + offset
        offset += n - 1
    if not offset:
        raise ValueError("The selected crop has no annotation")
    for name, pixels in (("nuclei.png", samples), ("labels.png", truth)):
        if not cv2.imwrite(str(assets / name), pixels):
            raise OSError(f"Could not write {name}")
    provenance = {
        "dataset": "BBBC039v1",
        "license": "CC0-1.0",
        "split": "test",
        "publisher": "https://bbbc.broadinstitute.org/BBBC039",
        "crop_xywh": [left, top, side, side],
        "reference_instances": offset,
        "source_image": {"member": image_member, "sha256": hashlib.sha256(image_raw).hexdigest()},
        "source_mask": {"member": mask_member, "sha256": hashlib.sha256(mask_raw).hexdigest()},
        "bundled_files": {
            name: hashlib.sha256((assets / name).read_bytes()).hexdigest()
            for name in ("nuclei.png", "labels.png")
        },
    }
    (assets / "sources.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return offset


def build(archives, output):
    project, assets = output / "cellpose_nuclei.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh example destination")
    assets.mkdir(parents=True)
    expected = write_fixtures(archives, assets)

    registry, graph = builtin_registry(), Graph()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:

        def load(key, title, filename, position):
            return add(
                "input.file",
                key,
                title,
                position,
                path=f"assets/{filename}",
                path_base="project",
                color_format="gray",
                pixel_depth="unchanged",
            )

        image = load("source", "Load BBBC039 fluorescence crop", "nuclei.png", [0, 95])
        truth = load("truth", "Load manual labels", "labels.png", [0, 355])
        model = add(
            "ml.cellpose_segment",
            "segment",
            "Segment nuclei on CPU",
            [345, 95],
            model_path="../../../.local/models/cellpose/cpsam_v2",
            model_sha256=MODEL_SHA256,
            emit_diagnostics=True,
        )
        measured = add(
            "inspect.measure_label_regions", "measured", "Measure detected nuclei", [685, 95]
        )
        reference = add(
            "inspect.measure_label_regions", "reference", "Measure manual labels", [685, 355]
        )
        graph.connect(image.id, "image", model.id, "image")
        graph.connect(model.id, "labels", measured.id, "labels")
        graph.connect(truth.id, "image", reference.id, "labels")
        note = add("layout.comment", "note", "BBBC039v1 fluorescence nuclei", [0, -135])
        note.node_size = "large"
        note.description = (
            f"BBBC039v1, Caicedo et al. 2018, Broad Bioimage Benchmark Collection (CC0). "
            f"The crop has {expected} manual labels. Compare the two measurement outputs."
        )
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise ValueError(checked["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archives, args.output)
