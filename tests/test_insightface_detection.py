"""Check isolated SCRFD execution, source geometry, and the model pin."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.insightface_detection import InsightFaceDetect, _interpreter
from opencv_dataflow.parameter_validation import ValidationError

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/custom tools/insightface_scrfd"


def test_model_pin_is_checked_before_starting_worker(monkeypatch):
    block = InsightFaceDetect(
        parameters={
            "model_path": str(EXAMPLE / "assets/scrfd_geometry.onnx"),
            "model_sha256": "0" * 64,
        }
    )
    monkeypatch.setattr(
        "opencv_dataflow.insightface_detection._interpreter",
        lambda: pytest.fail("A model with the wrong pin launched the worker"),
    )
    with pytest.raises(ValidationError, match="SHA-256 differs"):
        block.process({"image": np.zeros((32, 32), np.uint8)})


def test_saved_example_runs_native_scrfd_and_maps_results_to_source():
    try:
        _interpreter()
    except ValidationError as exc:
        pytest.skip(str(exc))
    graph = Graph.load(EXAMPLE / "insightface_scrfd.json", builtin_registry())
    try:
        graph.run()
        block = graph.blocks["detect"]
        assert block.state == "pass", block.error
        result = block.last_result
        report = result.outputs["report"]
        assert report["providers"] == ["CPUExecutionProvider"]
        assert report["native_count"] == 2
        assert report["network_size"] == [128, 128]
        assert report["resized_size"] == [128, 65]
        assert report["artifact"]["sha256"] == block.parameters["model_sha256"]
        assert result.outputs["count"] == 1
        item = result.outputs["collection"]["items"][0]
        assert item["id"] == 1
        assert item["score"] == pytest.approx(0.9)
        geometry = item["geometry"]
        np.testing.assert_allclose(geometry["bbox"], [60, 16 * 81 / 65, 40, 32 * 81 / 65])
        assert [point["name"] for point in geometry["landmarks"]] == [
            "left_eye",
            "right_eye",
            "nose",
            "left_mouth_corner",
            "right_mouth_corner",
        ]
        nose = geometry["landmarks"][2]
        np.testing.assert_allclose(nose["xy"], [64.5 / 0.8 - 0.5, 32.5 * 81 / 65 - 0.5])
        assert len(result.drawings["SCRFD faces"].objects) == 6
        assert result.payloads["collection"]["ticket"]["value"] == "scrfd_chart.png"
        pixels = cv2.imread(str(EXAMPLE / "assets/scrfd_chart.png"))
        np.testing.assert_array_equal(result.outputs["image"], pixels)
    finally:
        graph.close()
