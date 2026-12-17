"""Verify the real weld registration replay and its low-confidence guard."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CASE = EXAMPLES / "applications/contour_profile"
SOURCE = EXAMPLES / "Simple Plugins/path_width/weld_bead/assets"
NAME = "20230930_21h03m42s_B11_1"


def load_image(path, mode):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), mode)


@pytest.mark.local_examples
def test_real_weld_registration_corrects_displacement_and_rejects_weak_fit(tmp_path):
    case = tmp_path / "relocated replay"
    shutil.copytree(CASE, case)
    saved = tmp_path / "new registration.json"
    with ProjectSession.open(case / "registration_replay.json") as session:
        session.save(saved)
    reference = load_image(SOURCE / f"{NAME}.png", cv2.IMREAD_COLOR)
    annotation = load_image(SOURCE / f"{NAME}_mask.png", cv2.IMREAD_GRAYSCALE)

    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        session.run()
        blocks = graph.blocks
        np.testing.assert_array_equal(blocks["photo"].last_result.outputs["image"], reference)
        np.testing.assert_array_equal(blocks["mask"].last_result.outputs["image"], annotation)
        plate = blocks["plate"].last_result.outputs["mask"] != 0
        assert plate.sum() == 360 * 126
        assert not np.any((annotation != 0) & plate)
        fit = blocks["ecc"].last_result
        expected = [[1, 0, 18], [0, 1, -12], [0, 0, 1]]
        assert fit.passed and fit.outputs["coefficient"] >= 0.98
        np.testing.assert_allclose(
            fit.outputs["transform"]["source_to_target"], expected, atol=0.02,
        )
        np.testing.assert_array_equal(blocks["corrected"].last_result.outputs["image"], annotation)
        raw, aligned = (blocks[key].last_result for key in ("raw", "aligned"))
        assert not raw.passed and aligned.passed
        assert raw.outputs["maximum_deviation"] == pytest.approx(np.hypot(18, 12), abs=0.01)
        assert raw.outputs["violation_count"] > 0
        assert aligned.outputs["maximum_deviation"] < 0.01
        assert aligned.outputs["violation_count"] == 0
        assert "out of tolerance" in raw.drawings
        assert "out of tolerance" not in aligned.drawings
        for key, source in [("raw_view", "shifted_photo"), ("aligned_view", "ecc")]:
            overlay = blocks[key].last_result.outputs["image"]
            photo = blocks[source].last_result.outputs["image"]
            assert overlay.shape == photo.shape and np.any(overlay != photo)

    with ProjectSession.open(saved) as session:
        blocks = session.graph.blocks
        blocks["ecc"].parameters["max_iterations"] = 1
        session.run()
        fit = blocks["ecc"].last_result
        assert not fit.passed
        assert fit.outputs["coefficient"] < 0.98
        assert fit.fail_reasons[0]["code"] == "ecc_below_minimum"
        assert not blocks["raw"].last_result.passed
        assert blocks["raw_view"].last_result is not None
        assert all(
            blocks[key].last_result is None for key in ("corrected", "aligned", "aligned_view")
        )
