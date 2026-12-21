"""Check exact pixel sampling and the saved PCB matrix operations graph."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.image_statistics import SampleImagePixel
from opencv_dataflow.images import ImageArray


def test_reads_native_rgba_channel_and_wired_coordinates():
    array = ImageArray(
        np.array([[[10, 20, 30, 40], [100, 200, 300, 400]]], np.uint16), "rgba",
    )
    probe = SampleImagePixel(parameters={"channel": "A", "x": 0, "y": 0})
    result = probe.execute({"image": array, "x": 1, "y": 0})
    assert result is not None, probe.error
    assert result.outputs["value"] == 400
    assert result.outputs["sample"] == {
        "point": [1, 0], "image_size": [2, 1], "encoding": "rgba", "dtype": "uint16",
        "channel": "A", "values": {"R": 100, "G": 200, "B": 300, "A": 400},
    }
    assert result.drawings["Sampled pixel"].objects[0].points == ((1.0, 0.0),)
    np.testing.assert_array_equal(result.outputs["image"], array)


def test_signed_sample_preserves_value_and_rejects_bad_coordinates():
    array = np.array([[12, -485]], np.int16)
    probe = SampleImagePixel(parameters={"x": 1})
    valid = probe.execute({"image": array})
    assert valid.outputs["value"] == -485
    assert valid.outputs["sample"]["dtype"] == "int16"
    for coordinate, message in (
        (-1, "X must be"), (2, "X must be"), (0.25, "conversion must be exact"),
    ):
        assert probe.execute({"image": array, "x": coordinate}) is None
        assert not probe.current_emissions
        assert message in probe.error


def test_unavailable_channel_and_nonfinite_sample_emit_nothing():
    array = np.array([[0.5, np.nan]], np.float32)
    missing_channel = SampleImagePixel(parameters={"channel": "G"})
    assert missing_channel.execute({"image": array}) is None
    assert "channel" in missing_channel.error.lower() and not missing_channel.current_emissions
    nonfinite = SampleImagePixel(parameters={"x": 1})
    assert nonfinite.execute({"image": array}) is None
    assert "nonfinite" in nonfinite.error and not nonfinite.current_emissions


@pytest.mark.local_examples
def test_real_pcb_crop_replays_against_independent_matrix_operations():
    path = (
        Path(__file__).resolve().parents[1] / "examples" / "OpenCV Python Samples"
        / "image_matrix_operations" / "project.json"
    )
    graph = Graph.load(path, builtin_registry())
    try:
        graph.run()
        blocks = graph.blocks
        assert all(block.state == "pass" for block in blocks.values() if not block.layout_only)
        outputs = {
            key: block.last_result.outputs
            for key, block in blocks.items() if not block.layout_only
        }
        expected = outputs["source"]["image"][75:235, 120:360]
        np.testing.assert_array_equal(outputs["crop"]["image"], expected)
        assert outputs["color"]["sample"]["values"] == {"B": 145, "G": 148, "R": 144}
        assert outputs["color"]["value"] == 144
        edited = expected.copy()
        edited[70, 90] = 0
        np.testing.assert_array_equal(outputs["edited"]["image"], edited)
        assert outputs["edited"]["sample"]["values"] == {"B": 0, "G": 0, "R": 0}
        gray = cv2.cvtColor(expected, cv2.COLOR_BGR2GRAY)
        np.testing.assert_array_equal(outputs["gray"]["image"], gray)
        np.testing.assert_array_equal(outputs["float"]["image"], (gray / 255).astype(np.float32))
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        np.testing.assert_array_equal(outputs["sobel"]["gradient"], dx)
        assert outputs["derivative"]["value"] == -485.0
        expected_display = cv2.normalize(dx, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        np.testing.assert_array_equal(outputs["display"]["image"], expected_display)
    finally:
        graph.close()
