"""Semantic class scoring and the real, sparse VisA replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.segmentation_evaluation import EvaluateSegmentation
from opencv_dataflow.tickets import TicketClock

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE = EXAMPLES / "OpenCV Python Samples/semantic_pixel_evaluation"


def test_class_metrics_include_false_positives_and_penalize_unknown_predictions():
    block = EvaluateSegmentation(parameters={"class_names": ["Background", "A", "B", "Absent"]})
    ref = np.array([[0, 0, 1, 1, 2, 2, 255, -1]], np.int16)
    pred = np.array([[0, 1, 1, -1, 1, 1, 999, 999]], np.int32)
    result = block.execute({"reference": ref, "prediction": pred})
    info = result.outputs["report"]
    assert info["confusion"] == [[1, 1, 0, 0, 0], [0, 1, 0, 0, 1], [0, 2, 0, 0, 0],
                                 [0, 0, 0, 0, 0]]
    assert info["scored_pixels"] == 6 and info["void_pixels"] == 2
    assert info["unknown_predictions"] == 1
    assert info["pixel_accuracy"] == pytest.approx(2 / 6)
    assert info["mean_iou"] == pytest.approx((0.5 + 0.2) / 3)
    assert info["mean_class_accuracy"] == pytest.approx(1 / 3)
    assert info["classes"][3]["iou"] is None
    np.testing.assert_array_equal(result.outputs["errors"], [[0, 255, 0, 255, 255, 255, 0, 0]])


def test_disabling_background_restricts_class_average_and_respects_mask():
    block = EvaluateSegmentation(parameters={
        "reference_void_ids": [65535], "include_background": False, "minimum_mean_iou": 0.75,
    })
    result = block.execute({
        "reference": np.array([[0, 1, 1, 65535, 18]], np.uint16),
        "prediction": np.array([[0, 1, 0, 18, 18]], np.int16),
        "mask": np.array([[255, 255, 255, 255, 0]], np.uint8),
    })
    assert result.outputs["mean_iou"] == 0.5
    assert result.outputs["report"]["pixel_accuracy"] == pytest.approx(2 / 3)
    assert result.outputs["report"]["selected_pixels"] == 4
    assert result.passed is False


def test_all_void_has_no_score_and_no_false_pass():
    block = EvaluateSegmentation()
    result = block.execute({
        "reference": np.full((2, 3), 255, np.uint8),
        "prediction": np.ones((2, 3), np.uint8),
    })
    assert result.passed is False and result.score is None
    assert result.outputs["mean_iou"] is NO_VALUE
    assert result.outputs["report"]["scored_pixels"] == 0
    assert not result.outputs["errors"].any()


@pytest.mark.parametrize("fault", ["reference", "prediction", "ticket", "frame", "shape"])
def test_invalid_label_maps_clear_previous_emissions(fault):
    block = EvaluateSegmentation()
    valid = np.array([[0, 1], [1, 0]], np.uint8)
    assert block.execute({"reference": valid, "prediction": valid}).passed
    inputs = {"reference": valid, "prediction": valid}
    if fault in ("reference", "prediction"):
        inputs[fault] = np.array([[0, 7], [1, 0]], np.int32)
    elif fault == "shape":
        inputs["prediction"] = valid[:, :1]
    elif fault == "ticket":
        clock = TicketClock()
        inputs = {key: ValuePacket(value, {"ticket": clock.issue(key)})
                  for key, value in inputs.items()}
    else:
        inputs = {key: ValuePacket(value, {"spatial": frame([2, 2], key)})
                  for key, value in inputs.items()}
    assert block.execute(inputs) is None
    assert block.state == "error"
    assert not block.current_emissions


@pytest.mark.local_examples
@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_real_visa_graph_receipts(profile):
    reg = builtin_registry()
    for filename, expected, accepted in (
        ("project.json", [[11095, 134, 0], [137, 9699, 0]], True),
        ("tight_threshold.json", [[11229, 0, 0], [1775, 8061, 0]], False),
    ):
        graph = Graph.load(EXAMPLE / filename, reg)
        try:
            graph.set_run_profile(profile)
            graph.run()
            result = graph.blocks["evaluation"].last_result
            assert result.outputs["report"]["confusion"] == expected
            assert result.outputs["report"]["scored_pixels"] == 21065
            assert result.outputs["report"]["void_pixels"] == 300685
            assert graph.blocks["judgment"].last_result.final_judgment is accepted
        finally:
            graph.close()
