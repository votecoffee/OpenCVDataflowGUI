"""Build balanced-mean clipping controls from a pinned ARMBench photograph."""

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
PATCH_ORIGIN = (197, 429)
REASON = "camera_lighting_clipping_alarm"
CONTROLS = (
    ("assets/lighting_clip_warning.png", 8, 255, "warning"),
    ("assets/lighting_clip_high.png", 11, 255, "alarm"),
    ("assets/lighting_clip_low.png", 11, 0, "alarm"),
)


def balance_blue_channel(image, size, level):
    x, y, width, height = REGION
    left, top = PATCH_ORIGIN[0] - x, PATCH_ORIGIN[1] - y
    channel = image[y:y + height, x:x + width, 0]
    rest = np.ones(channel.shape, bool)
    rest[top:top + size, left:left + size] = False
    values = channel[rest].astype(float)
    desired = float(channel.sum()) - level * size**2
    if not 0 <= desired <= 255 * len(values):
        raise ValueError("Patch is too large to keep the region mean")
    if desired <= values.sum():
        compensated = values * (desired / values.sum())
    else:
        headroom = 255 - values
        compensated = 255 - headroom * ((255 * len(values) - desired) / headroom.sum())
    channel[rest] = np.rint(compensated).astype(np.uint8)
    channel[~rest] = level


def build_assets():
    provenance = json.loads((HERE / "provenance.json").read_bytes())
    pin = provenance["asset_sha256"][Path(ORIGINAL).name]
    raw = (HERE / ORIGINAL).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("The attributed ARMBench photograph no longer matches its hash")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (512, 612, 3):
        raise ValueError("The original must use the tote station's taught image grid")
    evidence = {
        "dataset": provenance["dataset"],
        "license": provenance["license"],
        "source": ORIGINAL,
        "source_sha256": pin,
        "lighting_region_xywh": REGION,
        "controls": [],
    }
    for path, size, level, _ in CONTROLS:
        control = image.copy()
        balance_blue_channel(control, size, level)
        ok, encoded = cv2.imencode(".png", control, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise OSError(f"Could not encode {path}")
        (HERE / path).write_bytes(encoded)
        evidence["controls"].append({
            "path": path,
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "blue_patch_xywh": [*PATCH_ORIGIN, size, size],
            "blue_value": level,
            "compensation": "Scale remaining blue toward black or white to preserve the mean",
        })
    (HERE / "lighting_clipping_provenance.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return {ORIGINAL: pin, **{row["path"]: row["sha256"] for row in evidence["controls"]}}


def build_project(hashes):
    graph = Graph.load(HERE / "project.json", make_registry())
    try:
        cases = [(ORIGINAL, "healthy"), *((path, state) for path, _, _, state in CONTROLS)]
        source = graph.blocks["source"]
        source.name = "Replay real lighting and balanced-mean edits"
        source.parameters["paths"] = [path for path, _ in cases]
        monitor = graph.blocks["monitor"]
        monitor.name = "Check fixture brightness and clipping"
        monitor.parameters.update(
            check_position=False, check_focus=False, auto_foreground=False,
            check_lighting_clipping=True, lighting_clipping_warning=2.0,
            lighting_clipping_alarm=5.0,
        )
        graph.blocks["credits"].description = (
            "ARMBench Sparrow Object Segmentation, Amazon.com, Inc., CC BY 4.0. "
            "Three controls clip a blue patch and compensate the remaining blue samples."
        )
        graph.example_note = ExampleNote(
            "Detect local lighting clipping with a stable mean",
            "Compare an unedited tote exposure with bright and dark patches that preserve "
            "the inspected region's mean. The added clipping drives its own warning and alarm.",
        )
        validation = graph.validation_sets[0]
        validation.update(id="station_lighting_clipping", name="Tote station lighting clipping")
        validation["cases"] = [
            {
                "id": Path(path).stem, "path": path, "image_sha256": hashes[path],
                "expectation": "must_fail" if state == "alarm" else "must_pass",
                **({"preferred_fail_reason": REASON} if state == "alarm" else {}),
            }
            for path, state in cases
        ]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "lighting_clipping.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_project(build_assets())
