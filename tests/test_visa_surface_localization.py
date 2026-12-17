"""Verify live localization review without changing the real inspection decisions."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.payloads import NO_VALUE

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
