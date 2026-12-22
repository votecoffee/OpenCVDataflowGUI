"""Verify live localization review without changing the real inspection decisions."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

CASE = Path(__file__).resolve().parents[1] / "examples/applications/surface_defect_inspection"


def read_image(path, mode):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), mode)


@pytest.mark.local_examples
def test_surface_localization_keeps_pixels_and_ticket_verdicts_after_save_as(tmp_path):
    moved = tmp_path / "moved review"
    shutil.copytree(CASE, moved)
    saved = tmp_path / "localization copy.json"
    with ProjectSession.open(moved / "localization_review.json") as session:
        session.save(saved)

    baseline = json.loads((moved / "evaluation.json").read_bytes())["holdout"]
    anomalies = [row for row in baseline if row["label"] == "anomaly"]
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        review = graph.blocks["localization"]
        for row in anomalies:
            session.run()
            photo = read_image(moved / "assets" / row["image"], cv2.IMREAD_COLOR)
            label = read_image(moved / "assets" / f"truth-{row['image']}", cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(graph.blocks["photo"].last_result.outputs["image"], photo)
            np.testing.assert_array_equal(graph.blocks["truth"].last_result.outputs["image"], label)
            tool = graph.blocks["surface"].last_result
            assert tool.passed == row["actual_pass"]
            assert graph.blocks["final"].last_result.outputs["judgment"]["passed"] == tool.passed

            outputs = review.last_result.outputs
            measured = outputs["measurements"]
            assert measured["reference_pixels"] == row["labeled_pixels"]
            assert measured["sample_pixels"] == row["flagged_pixels"]
            assert measured["intersection_pixels"] == row["overlap_pixels"]
            assert measured["iou"] == pytest.approx(row["mask_iou"], abs=1e-6)
            missing = (label != 0) & (tool.outputs["defect_mask"] == 0)
            extra = (label == 0) & (tool.outputs["defect_mask"] != 0)
            np.testing.assert_array_equal(outputs["missing"] != 0, missing)
            np.testing.assert_array_equal(outputs["extra"] != 0, extra)
            assert np.all(outputs["preview"][missing] == (30, 80, 240))
            assert np.all(outputs["preview"][extra] == (220, 80, 220))
            np.testing.assert_array_equal(
                graph.blocks["review"].last_result.outputs["image"], outputs["preview"]
            )
            if row["flagged_pixels"] == 0:
                assert not measured["distance_valid"]
                assert outputs["distance"] is NO_VALUE

        tickets = graph.ticket_results.snapshot()["tickets"]
        assert [(r["ticket"]["value"], r["status"]) for r in tickets] == [
            (row["image"], "final_pass" if row["actual_pass"] else "final_fail")
            for row in anomalies
        ]
        stills = graph.filmstrip.snapshot()
        assert [(r["filename"], r["state"]) for r in stills] == [
            (row["image"], "pass" if row["actual_pass"] else "fail") for row in anomalies
        ]
        assert all(r["thumbnail"] for r in stills)


@pytest.mark.local_examples
def test_refined_footprints_keep_the_original_ticket_verdicts_after_save_as(tmp_path):
    saved = tmp_path / "footprint review.json"
    with ProjectSession.open(CASE / "footprint_refinement.json") as session:
        session.save(saved)
    expected = json.loads((CASE / "footprint_evaluation.json").read_bytes())["cases"]
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        for row in expected:
            graph.run()
            final = graph.blocks["final"].last_result.outputs["judgment"]
            assert final["passed"] is row["inspection_pass"]
            seed = graph.blocks["surface"].last_result.outputs["defect_mask"] != 0
            refinement = graph.blocks["refine"].last_result
            grown = refinement.outputs["mask"] != 0
            assert np.all(grown[seed])
            assert refinement.outputs["steps"] == row["steps"]
            for block, key in (("localization", "baseline"), ("grown", "refined")):
                measured = graph.blocks[block].last_result.outputs["measurements"]
                assert measured["sample_pixels"] == row[key]["mask_pixels"]
                assert measured["intersection_pixels"] == row[key]["overlap_pixels"]
                assert measured["iou"] == pytest.approx(row[key]["iou"], abs=1e-6)
            preview = graph.blocks["grown"].last_result.outputs["preview"]
            np.testing.assert_array_equal(
                graph.blocks["review"].last_result.outputs["image"], preview,
            )
        assert [(item["filename"], item["state"]) for item in graph.filmstrip.snapshot()] == [
            (row["image"], "pass" if row["inspection_pass"] else "fail") for row in expected
        ]


def test_exported_refiner_respects_support_connectivity_and_step_limit():
    from opencv_dataflow.blocks import builtin_registry
    from opencv_dataflow.toolblocks import ToolBlock

    contrast = np.zeros((12, 18), np.uint8)
    contrast[5, 2:10] = 15
    contrast[8, 13:16] = 30
    seed = np.zeros_like(contrast)
    seed[5, 2] = 255
    contrast[5, 2] = 10  # Accepted seeds can outlive an edit to the weak threshold.
    support = np.full_like(contrast, 255)
    support[5, 8] = 0
    seed[11, 15] = 255
    support[11, 15] = 0
    tool = ToolBlock.read(
        CASE / "toolblocks/seeded_footprint_refinement.toolblock.json", builtin_registry(),
    )
    try:
        context = {"ticket": TicketClock().issue("fixture"), "spatial": frame([18, 12], "fixture")}
        inputs = {
            "contrast_map": ValuePacket(contrast, context),
            "inspection_mask": ValuePacket(support, context),
            "seed_mask": ValuePacket(seed, context),
        }
        grown = tool.execute(inputs)
        assert grown is not None and grown.passed, tool.error
        expected = np.zeros_like(contrast)
        expected[5, 2:8] = 255
        np.testing.assert_array_equal(grown.outputs["mask"], expected)
        assert grown.outputs["steps"] == 5

        tool.parameters["maximum_iterations"] = 1
        limited = tool.execute(inputs)
        assert limited is not None and not limited.passed, tool.error
        assert limited.outputs["mask"] is NO_VALUE
        assert limited.outputs["steps"] == 1
    finally:
        tool.graph.close()
