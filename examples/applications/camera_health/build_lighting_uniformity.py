"""Build even-mean lighting controls from the pinned ARMBench photograph."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
ORIGINAL = "assets/EZ5895NGB8.jpg"
REGION = (190, 423, 58, 30)
FAILURE = "camera_lighting_uniformity_alarm"
CONTROLS = (
    ("assets/lighting_uneven_warning.png", 12),
    ("assets/lighting_uneven_alarm.png", 24),
)


def build_assets():
    source = json.loads((HERE / "provenance.json").read_bytes())
    raw = (HERE / ORIGINAL).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != source["asset_sha256"][Path(ORIGINAL).name]:
        raise ValueError("The original ARMBench photograph must match the pinned source")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (512, 612, 3):
        raise ValueError("The original must match the taught tote grid")
    record = {
        "dataset": source["dataset"],
        "license": source["license"],
        "source": ORIGINAL,
        "source_sha256": digest,
        "lighting_region_xywh": REGION,
        "controls": [],
    }
    x, y, width, height = REGION
    mid = width // 2
    for path, offset in CONTROLS:
        control = image.copy()
        patch = control[y:y + height, x:x + width, 0]
        adjusted = patch.astype(np.int16)
        adjusted[:, :mid] += offset
        adjusted[:, mid:] -= offset
        if adjusted.min() <= 0.01 * 255 or adjusted.max() >= 0.99 * 255:
            raise ValueError("The control must leave both halves above black and below white")
        patch[:] = adjusted
        ok, encoded = cv2.imencode(".png", control, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise OSError(f"Could not encode {path}")
        (HERE / path).write_bytes(encoded)
        record["controls"].append({
            "path": path,
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "left_blue_offset": offset,
            "right_blue_offset": -offset,
        })
    (HERE / "lighting_uniformity_provenance.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return {ORIGINAL: digest, **{row["path"]: row["sha256"] for row in record["controls"]}}


def build_project(hashes):
    graph = Graph.load(HERE / "lighting_clipping.json", make_registry())
    try:
        graph.blocks["source"].name = "Replay original and balanced lighting changes"
        graph.blocks["source"].parameters["paths"] = list(hashes)
        monitor = graph.blocks["monitor"]
        monitor.name = "Compare mean, clipping and uneven lighting"
        monitor.parameters.update(
            check_lighting_uniformity=True, lighting_uniformity_warning=8.0,
            lighting_uniformity_alarm=15.0,
        )
        graph.blocks["credits"].description = (
            "ARMBench Sparrow Object Segmentation, Amazon.com, Inc., CC BY 4.0. "
            "The controls brighten one half of the left fixture region and darken the other."
        )
        graph.example_note = ExampleNote(
            "Detect uneven lighting on a fixed fixture",
            "Compare mean brightness, clipping and spatial lighting changes on a real tote photo. "
            "Balanced brightening and darkening keep the mean and clipping checks healthy.",
        )
        validation = graph.validation_sets[0]
        validation.update(id="station_lighting_uniformity", name="Tote station lighting uniformity")
        validation["cases"] = [
            {
                "id": Path(path).stem, "path": path, "image_sha256": digest,
                "expectation": "must_fail" if path == CONTROLS[-1][0] else "must_pass",
                **({"preferred_fail_reason": FAILURE} if path == CONTROLS[-1][0] else {}),
            }
            for path, digest in hashes.items()
        ]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "lighting_uniformity.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_project(build_assets())
