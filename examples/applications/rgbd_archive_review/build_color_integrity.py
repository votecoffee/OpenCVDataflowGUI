"""Verify the camera colors in an organized PCD and two depth-identical controls."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.cloud_io import read_cloud, write_cloud
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
CASES = (
    ("color_integrity.json", "measured.pcd", None,
     "Verify original XYZ and RGB against the same recorded camera frame."),
    ("swapped_channels.json", "swapped_channels.pcd", "cloud_color_out_of_tolerance",
     "The recorded XYZ and coverage still match when the archived red and blue are swapped."),
    ("missing_color.json", "missing_color.pcd", "cloud_color_missing",
     "A geometry-only archive passes depth verification and holds the requested color check."),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    facts = json.loads((HERE / "provenance.json").read_bytes())
    expected = facts["fixture_sha256"]
    relevant = ("measured.pcd", "color.png", "depth.png", "observed_mask.png")
    for name in relevant:
        if sha(ASSETS / name) != expected[name]:
            raise ValueError(f"Original archive or capture changed: {name}")
    archive = read_cloud(ASSETS / "measured.pcd")
    if archive.colors is None:
        raise ValueError("The original archive must include RGB")
    modified = (
        ("swapped_channels.pcd", replace(archive, colors=archive.colors[:, ::-1])),
        ("missing_color.pcd", replace(archive, colors=None)),
    )
    for filename, cloud in modified:
        write_cloud(
            ASSETS / filename, cloud, pcd_encoding="binary_compressed",
            pcd_organization="source_pixels",
        )
    details = {
        "dataset": "T-LESS PrimeSense BOP19 scene 1 frame 220",
        "license": "CC BY 4.0",
        "unchanged_sources_sha256": {name: expected[name] for name in relevant},
        "control_archives": {
            "swapped_channels.pcd": {"rgb_transform": [2, 1, 0]},
            "missing_color.pcd": {"rgb_field": "removed"},
        },
    }
    for filename, info in details["control_archives"].items():
        info["sha256"] = sha(ASSETS / filename)
    (HERE / "color_integrity_provenance.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build(registry, filename, archive, reason, purpose):
    graph = Graph.load(HERE / "project.json", registry)
    try:
        graph.example_note = ExampleNote("Verify archived camera color", purpose)
        graph.blocks["scope"].description += " " + purpose
        graph.blocks["archive"].parameters["path"] = f"assets/{archive}"
        projector = graph.blocks["project"]
        projector.name = "Reproject and verify archived RGB"
        projector.parameters.update(color_alignment="pixel_grid", color_channel_tolerance=0)
        projector.exposed_inputs.append("reference_color")
        projector.exposed_outputs.append("color_mismatch_mask")
        graph.blocks["judgment"].name = "Record depth and color judgment"

        overlay = registry.create("cv.overlay_result_graphics", block_id="color_review")
        overlay.name = "Show mismatching colors on the camera image"
        overlay.position = [1090, -140]
        overlay.exposed_inputs = ["image", "graphics_1"]
        projector.exposed_outputs.append("result_graphics")
        graph.add(overlay)
        review = registry.create("output.filmstrip_image", block_id="filmstrip")
        review.name = "Show archive color review in the filmstrip"
        review.position = [1450, -140]
        graph.add(review)
        for connection in (
            ("color", "image", "project", "reference_color"),
            ("color", "image", overlay.id, "image"),
            ("project", "result_graphics", overlay.id, "graphics_1"),
            (overlay.id, "image", review.id, "image"),
        ):
            graph.connect(*connection)

        case = {
            "id": Path(filename).stem,
            "path": "assets/color.png",
            "expectation": "must_fail" if reason else "must_pass",
        }
        if reason:
            case["preferred_fail_reason"] = reason
        graph.validation_sets = [{
            "id": "archive_color_control",
            "name": "Archive color control",
            "source": "color",
            "judgment": "judgment",
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [case],
        }]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / filename)
    finally:
        graph.close()


if __name__ == "__main__":
    prepare()
    registry = make_registry()
    for case in CASES:
        build(registry, *case)
