"""Check isolated SCRFD execution, source geometry, and the model pin."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.insightface_detection import InsightFaceDetect, _interpreter
from opencv_dataflow.parameter_validation import ValidationError

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/Optional packages/InsightFace"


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


def test_portrait_example_retains_external_paths_on_save_as(tmp_path):
    original = Graph.load(EXAMPLE / "astronaut_scrfd.json", builtin_registry())
    expected_source = (EXAMPLE / original.blocks["source"].parameters["path"]).resolve()
    expected_model = (EXAMPLE / original.blocks["detect"].parameters["model_path"]).resolve()
    assert cv2.imread(str(expected_source)).shape == (512, 512, 3)
    try:
        original.save(tmp_path / "snapshot.json")
        relative_source = original.blocks["source"].parameters["path"]
        relative_model = original.blocks["detect"].parameters["model_path"]
        assert (tmp_path / relative_source).resolve() == expected_source
        assert (tmp_path / relative_model).resolve() == expected_model
        assert list(tmp_path.iterdir()) == [tmp_path / "snapshot.json"]
    finally:
        original.close()


def test_saved_portrait_detects_one_face_and_five_landmarks():
    graph = Graph.load(EXAMPLE / "astronaut_scrfd.json", builtin_registry())
    try:
        model = graph.blocks["detect"].parameters["model_path"]
        if not (EXAMPLE / model).is_file():
            pytest.skip("Install the pinned research model to run real-photo inference")
        try:
            _interpreter()
        except ValidationError as exc:
            pytest.skip(str(exc))
        graph.run()
        block = graph.blocks["detect"]
        assert block.state == "pass", block.error
        result = block.last_result
        assert result.outputs["count"] == 1
        item = result.outputs["collection"]["items"][0]
        assert item["score"] > 0.7
        geometry = item["geometry"]
        np.testing.assert_allclose(geometry["bbox"], [180, 60, 91, 120], atol=4)
        assert len(geometry["landmarks"]) == 5
        assert all(point["in_image"] for point in geometry["landmarks"])
        assert len(result.drawings["SCRFD faces"].objects) == 6
    finally:
        graph.close()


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
