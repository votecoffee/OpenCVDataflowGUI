"""Build original and subpixel-shifted replays of an organized RGB-D archive."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.cloud_io import read_cloud, write_cloud
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
PATCH = (55, 80, 20, 20)
SHIFT = 0.25
SHIFTED = "shifted_pixel_centers.pcd"


def prepare():
    facts = json.loads((HERE / "provenance.json").read_bytes())
    original = ASSETS / "measured.pcd"
    source_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    if source_hash != facts["fixture_sha256"][original.name]:
        raise ValueError("The reviewed measured archive has changed")
    cloud = read_cloud(original)
    x, y, width, height = PATCH
    u, v = cloud.pixels.T
    selected = (x <= u) & (u < x + width) & (y <= v) & (v < y + height)
    if not np.any(selected):
        raise ValueError("The control patch has no measured points")
    points = cloud.points.copy()
    focal = float(facts["camera_matrix_crop"][0][0])
    points[selected, 0] += SHIFT * points[selected, 2] / focal
    shifted = ASSETS / SHIFTED
    write_cloud(
        shifted, replace(cloud, points=points), pcd_encoding="binary_compressed",
        pcd_organization="source_pixels",
    )
    details = {
        "source_archive_sha256": source_hash,
        "shifted_archive_sha256": hashlib.sha256(shifted.read_bytes()).hexdigest(),
        "stored_pixel_patch_xywh": PATCH,
        "horizontal_projection_shift_px": SHIFT,
        "changed_points": int(selected.sum()),
        "sha256_scope": "bundled measured and shifted PCD files",
    }
    (HERE / "pixel_center_provenance.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build(registry, filename, cloud_name, shifted):
    graph = Graph.load(HERE / "color_integrity.json", registry)
    try:
        subject = "Verify archived subpixel locations"
        purpose = (
            "The edited camera-X values move the points within their original raster cells."
            if shifted else "Verify the intact archive against the original camera model."
        )
        graph.example_note = ExampleNote(subject, purpose)
        graph.blocks["scope"].description += " " + purpose
        graph.blocks["archive"].parameters["path"] = f"assets/{cloud_name}"
        projector = graph.blocks["project"]
        projector.name = "Verify source pixel centers, depth and RGB"
        projector.parameters["source_pixel_tolerance"] = 0.1
        projector.exposed_outputs.append("source_pixel_mismatch_mask")
        graph.blocks["color_review"].name = "Show archive pixel mismatches"
        graph.blocks["judgment"].name = "Record the complete archive verdict"
        [validation] = graph.validation_sets
        validation.update(id="archive_pixel_centers", name="Archive pixel-center control")
        [case] = validation["cases"]
        case.update(id=Path(filename).stem, expectation="must_fail" if shifted else "must_pass")
        if shifted:
            case["preferred_fail_reason"] = "cloud_source_pixel_error"
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / filename)
    finally:
        graph.close()


if __name__ == "__main__":
    prepare()
    registry = make_registry()
    build(registry, "pixel_centers.json", "measured.pcd", shifted=False)
    build(registry, "shifted_pixel_centers.json", SHIFTED, shifted=True)
