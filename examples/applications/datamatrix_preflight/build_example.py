"""Rebuild the photographed Data Matrix controls and their example project."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "datamatrix_reading/assets/IMG20260320081831.jpg"
SOURCE_SHA256 = "2fe62fc24fb7e2b548496dcd497085ecfe11319d76d8c3cfeac3e58ef88a40de"
DATASET = "https://github.com/Dynamsoft/datasets-from-dynamsoft"
REVISION = "12ab5aa7cc0f9070242c5c9f707d1b54f618bc80"
CASES = {
    "01_clear_photo.png": (None, "Cropped to x=953, y=761, width=158, height=225."),
    "02_low_contrast.png": (
        "datamatrix_contrast", "Cropped as above, then scaled by 0.42 and biased by 72.",
    ),
    "03_clipped_quiet_zone.png": (
        "datamatrix_quiet_unobserved", "Removed the leftmost 19 pixels of the clear crop.",
    ),
}


def build_assets():
    original = SOURCE.read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise ValueError("The source photograph differs from the reviewed Data Matrix photo")
    photograph = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
    crop = photograph[761:986, 953:1111]
    images = (crop, cv2.convertScaleAbs(crop, alpha=0.42, beta=72), crop[:, 19:])
    (HERE / "assets").mkdir(exist_ok=True)
    provenance = {
        "publisher": "Dynamsoft Corporation",
        "dataset": "Skewed Data Matrix",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "publisher_license": f"{DATASET}/blob/{REVISION}/LICENSE",
        "source_url": f"{DATASET}/blob/{REVISION}/skewed-datamatrix/{SOURCE.name}",
        "upstream_sha256": "c9ca440a1bc6c0ee2d1de3d220879ef80051bd05881df3d0c97f70497b43f386",
        "bundled_source": f"../datamatrix_reading/assets/{SOURCE.name}",
        "bundled_source_sha256": SOURCE_SHA256,
        "published_symbol": "case-165",
        "assets": [],
    }
    for (name, (reason, change)), image in zip(CASES.items(), images, strict=True):
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"Could not encode {name}")
        path = f"assets/{name}"
        (HERE / path).write_bytes(encoded.tobytes())
        provenance["assets"].append({
            "file": path, "sha256": hashlib.sha256(encoded.tobytes()).hexdigest(),
            "change": change, "expected_pass": reason is None, "expected_reason": reason,
        })
    (HERE / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def build_project():
    graph, registry = Graph(), make_registry()
    graph.bind_project_dir(HERE)

    def add(kind, id_, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=id_, parameters=parameters))
        block.name, block.position = title, list(position)
        return block

    source = add(
        "input.file", "replay", "Replay photographed symbols", (0, 130),
        path_base="project", source_mode="files", paths=[f"assets/{name}" for name in CASES],
    )
    source.exposed_outputs = ["image"]
    decode = add(
        "inspect.read_zxing", "decode", "Decode Data Matrix", (315, 0),
        format="DataMatrix", try_downscale=False, draw_overlay=False,
    )
    decode.exposed_inputs, decode.exposed_outputs = ["image"], ["codes"]
    check = add("inspect.datamatrix_preflight", "check", "Check camera image quality", (620, 130))
    check.exposed_inputs, check.exposed_outputs = ["image", "codes"], ["report", "overlay"]
    check.preview_output = "overlay"
    judge = add("inspect.final_judgment", "judge", "Record ticket judgment", (930, 30))
    judge.exposed_inputs, judge.exposed_outputs = ["value"], ["judgment"]
    review = add("output.filmstrip_image", "review", "Show preflight overlay", (930, 235))
    note = add("layout.comment", "credits", "Dynamsoft Data Matrix photograph", (0, 365))
    note.node_size = "large"
    note.description = (
        "Dynamsoft Skewed Data Matrix, CC BY 4.0. Three crops of the same photographed symbol. "
        "Run All to compare the clear crop with reduced contrast and a clipped margin."
    )
    graph.connect(source.id, "image", decode.id, "image")
    graph.connect(source.id, "image", check.id, "image")
    graph.connect(decode.id, "codes", check.id, "codes")
    graph.connect(check.id, "report", judge.id, "value")
    graph.connect(check.id, "overlay", review.id, "image")
    graph.validation_sets = [{
        "id": "datamatrix_preflight_controls",
        "name": "Data Matrix preflight controls",
        "source": source.id,
        "judgment": judge.id,
        "state_mode": "isolated",
        "allow_outputs": False,
        "cases": [
            {
                "id": Path(name).stem,
                "path": f"assets/{name}",
                "expectation": "must_fail" if reason else "must_pass",
                **({"preferred_fail_reason": reason} if reason else {}),
            }
            for name, (reason, _) in CASES.items()
        ],
    }]
    graph.save(HERE / "project.json")


if __name__ == "__main__":
    build_assets()
    build_project()
