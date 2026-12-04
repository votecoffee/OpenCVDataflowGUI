"""Check exact votes, Hough peak controls and downstream line collection use."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame

transform = pytest.importorskip("skimage.transform")
PROJECT = Path(__file__).resolve().parents[1] / "examples/skimage tools/hough_line/hough_line.json"


def _block(**parameters):
    return builtin_registry().create("skimage.hough_line", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_graph_filters_and_sorts_known_supported_spans(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["edges"].last_result
        result = graph.blocks["peaks"].last_result
        axes = result.outputs["axes"]
        accumulator = result.outputs["accumulator"]
        assert accumulator.dtype == np.float32
        assert accumulator.shape == (axes["rho_bins"], axes["theta_bins"])
        assert result.outputs["edge_pixel_count"] == 185
        assert axes["source_spatial"] == source.payloads["image"]["spatial"]
        assert result.payloads["accumulator"]["spatial"] != axes["source_spatial"]
        assert result.payloads["accumulator"]["ticket"] == source.payloads["image"]["ticket"]
        assert result.outputs["count"] == 3
        assert result.outputs["polar_lines"][0] == {
            "votes": 91,
            "rho_pixels": -28.0,
            "normal_angle_degrees": -90.0,
            "support_count": 91,
        }
        rho_row = int(-28 - axes["rho_start_pixels"])
        assert accumulator[rho_row, 0] == 91
        diagonal = result.outputs["polar_lines"][2]
        assert diagonal["normal_angle_degrees"] == pytest.approx(-45)
        assert diagonal["support_count"] == diagonal["votes"] == 24
        assert accumulator[rho_row, 45] == diagonal["votes"]
        assert bool(result.drawings) == bool(result.graphics) == (profile == "debug")

        rejected = graph.blocks["long_lines"].last_result.outputs["rejected"]
        assert rejected["count"] == 1
        assert rejected["items"][0]["metrics"]["length"] == pytest.approx(23 * np.sqrt(2))
        ordered = graph.blocks["ordered"].last_result
        assert ordered.payloads["collection"]["spatial"] == axes["source_spatial"]
        rows = ordered.outputs["collection"]["items"]
        assert [item["metrics"]["length"] for item in rows] == pytest.approx([70, 90])
        assert [item["metrics"]["center_x"] for item in rows] == pytest.approx([46, 63])
    finally:
        graph.close()


def test_masked_native_accumulator_and_ranked_peaks_match_shifted_normal_grid():
    edge = np.zeros((50, 64), np.uint8)
    cv2.line(edge, (4, 17), (50, 17), 255, 1)
    cv2.line(edge, (20, 4), (20, 45), 150, 1)
    cv2.line(edge, (55, 5), (55, 45), 255, 1)
    mask = np.full_like(edge, 255)
    mask[:, 54:] = 0
    spatial = frame([64, 50], "target")
    data = {
        name: ValuePacket(value, {"spatial": spatial})
        for name, value in (
            ("image", edge),
            ("mask", mask),
        )
    }
    block = _block(
        theta_start_degrees=30,
        angle_bins=60,
        minimum_votes=22,
        min_distance=5,
        min_angle=4,
        maximum_lines=6,
    )
    result = block.execute(data)
    assert result and result.passed, block.error
    theta = np.deg2rad(np.linspace(30, 210, 60, endpoint=False))
    acc, angles, rho = transform.hough_line(np.where(mask != 0, edge, 0), theta=theta)
    expected = transform.hough_line_peaks(
        acc,
        angles,
        rho,
        min_distance=5,
        min_angle=4,
        threshold=21,
        num_peaks=6,
    )
    np.testing.assert_array_equal(result.outputs["accumulator"], acc)
    found = result.outputs["polar_lines"]
    np.testing.assert_array_equal([line["votes"] for line in found], expected[0])
    np.testing.assert_allclose(
        [line["normal_angle_degrees"] for line in found], np.rad2deg(expected[1])
    )
    np.testing.assert_array_equal([line["rho_pixels"] for line in found], expected[2])
    assert {line["rho_pixels"] for line in found} == {17, -20}


def test_excessive_native_work_and_empty_inputs():
    block = _block(angle_bins=1440)
    assert block.execute({"image": np.zeros((2, 8192), np.uint8)}) is None
    assert "accumulator exceeds" in block.error

    block = _block(minimum_votes=1, min_distance=100, min_angle=100)
    assert block.execute({"image": np.ones((64, 64), np.uint8)}) is None
    assert "suppression work limit" in block.error
    empty = block.execute({"image": np.zeros((8, 9), np.uint8)})
    assert empty is not None and not empty.passed
    assert empty.outputs["polar_lines"] == []
    assert not empty.outputs["accumulator"].any()
    block.parameters["minimum_lines"] = 0
    assert block.execute({"image": np.zeros((8, 9), np.uint8)}).passed
