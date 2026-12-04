"""Compare Hough hypotheses to rotated edge fixtures and the native vote ranking."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE

transform = pytest.importorskip("skimage.transform")
PROJECT = (
    Path(__file__).resolve().parents[1] / "examples/skimage tools/hough_ellipse/hough_ellipse.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.hough_ellipse", parameters=parameters)


def _assert_reference(fit, angle):
    assert fit["shape"] == "ellipse"
    np.testing.assert_allclose(fit["center"], [70, 46], atol=0.75, rtol=0)
    np.testing.assert_allclose(fit["axis_lengths"], [62, 36], atol=1.2, rtol=0)
    assert abs((fit["angle_degrees"] - angle + 90) % 180 - 90) < 2


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_example_finds_rotated_ellipse_and_builds_a_framed_region(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["edges"].last_result.outputs["image"]
        detect = graph.blocks["detect"].last_result
        region = graph.blocks["inspection_region"].last_result
        fit = detect.outputs["best_fit"]
        _assert_reference(fit, 28)
        notes = detect.outputs["report"]
        assert notes["native_candidate_count"] > detect.outputs["count"] == 5
        assert notes["edge_pixel_count"] == 142 < np.count_nonzero(source)
        assert detect.outputs["collection"]["items"][0]["metrics"]["strength"] == fit["votes"]
        assert detect.payloads["best_fit"]["spatial"] == region.payloads["mask"]["spatial"]
        assert detect.payloads["best_fit"]["ticket"] == region.payloads["mask"]["ticket"]
        assert region.outputs["region"]["center"] == fit["center"]
        assert region.outputs["mask"][46, 70] == 255 and region.outputs["mask"][77, 20] == 0
        assert bool(detect.drawings) == (profile == "debug")
    finally:
        graph.close()


@pytest.mark.parametrize("angle", [-32, 90])
def test_native_votes_and_image_axis_orientation(angle):
    edge = np.zeros((101, 137), np.uint8)
    cv2.ellipse(edge, (70, 46), (31, 18), angle, 0, 360, 255, 1)
    block = _block(
        minimum_votes=10,
        accuracy=1.5,
        minimum_size=10,
        maximum_minor_radius=26,
        maximum_results=8,
    )
    result = block.execute({"image": edge})
    assert result is not None and result.passed, block.error
    _assert_reference(result.outputs["best_fit"], angle)
    native = transform.hough_ellipse(edge, threshold=9, accuracy=1.5, min_size=10, max_size=26)
    native = native[(native["a"] > 0) & (native["b"] > 0)]
    expected = native[np.argsort(-native["accumulator"], kind="stable")][:8]
    np.testing.assert_array_equal(
        [fit["votes"] for fit in result.outputs["ellipses"]], expected["accumulator"]
    )


def test_guards_and_empty_detection_use_distinct_outcomes():
    edge = np.zeros((32, 32), np.uint8)
    block = _block()
    result = block.execute({"image": edge})
    assert result is not None and not result.passed
    assert result.outputs["best_fit"] is NO_VALUE
    assert result.outputs["count"] == 0
    block.parameters["require_match"] = False
    result = block.execute({"image": edge})
    assert result.passed and result.outputs["collection"]["items"] == []

    assert block.execute({"image": np.ones_like(edge)}) is None
    assert "512 voting edges" in block.error
    cv2.ellipse(edge, (16, 16), (13, 9), 28, 0, 360, 255, 1)
    block.parameters.update(accuracy=0.1, maximum_minor_radius=64)
    assert block.execute({"image": edge}) is None
    assert "accumulator work limit" in block.error
    assert block.execute({"image": edge.astype(np.float32)}) is None
    assert "8-bit monochrome" in block.error
