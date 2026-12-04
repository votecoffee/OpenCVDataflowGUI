"""Height and depth cutoffs, native footprints, and saved plateau graphs."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame

morphology = pytest.importorskip("skimage.morphology")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/height_extrema/height_extrema.json"
)


def block(method, level, **parameters):
    field = "height" if method == "h_maxima" else "depth"
    return builtin_registry().create(f"skimage.{method}", parameters={field: level, **parameters})


@pytest.mark.parametrize("method,sign", [("h_maxima", 1), ("h_minima", -1)])
def test_saddle_prominence_and_inclusive_fractional_cutoff(method, sign):
    image = np.zeros((9, 16), np.int16)
    image[4, 3:13] = 6 * sign
    image[4, 3] = 10 * sign
    image[4, 12] = 7 * sign
    for threshold, expected_count in ((1, 2), (1.01, 1)):
        tool = block(method, threshold, shape="cross")
        result = tool.execute({"image": image})
        assert result is not None, tool.error
        assert result.outputs["pixel_count"] == expected_count
        assert result.outputs["mask"][4, 3] == 255
        assert (result.outputs["mask"][4, 12] == 255) == (threshold == 1)


@pytest.mark.parametrize("method", ["h_maxima", "h_minima"])
def test_full_signed_16_bit_range_is_preserved(method):
    peak, base = (32767, -32768) if method == "h_maxima" else (-32768, 32767)
    image = np.full((9, 12), base, np.int16)
    image[4:6, 6:9] = peak
    tool = block(method, 65535)
    result = tool.execute({"image": image})
    assert result is not None, tool.error
    np.testing.assert_array_equal(result.outputs["mask"] != 0, image == peak)
    np.testing.assert_array_equal(result.outputs["image"], image)
    assert result.outputs["image"].dtype == np.int16
    above_range = block(method, 65536)
    result = above_range.execute({"image": image})
    assert result is not None, above_range.error
    assert result.outputs["pixel_count"] == 0


@pytest.mark.parametrize("method,sign", [("h_maxima", 1), ("h_minima", -1)])
def test_float_footprint_matches_native_and_respects_diagonals(method, sign):
    image = np.zeros((9, 12), np.float64)
    image[4, 5] = sign * 0.8
    image[5, 6] = sign * 0.6
    footprints = (
        [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
        [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
    )
    for index, footprint in enumerate(footprints):
        tool = block(method, 0.5, shape="custom", custom_kernel=footprint)
        result = tool.execute({"image": image})
        assert result is not None, tool.error
        native = getattr(morphology, method)(image, 0.5, footprint=np.asarray(footprint))
        np.testing.assert_array_equal(result.outputs["mask"], native * np.uint8(255))
        assert result.outputs["pixel_count"] == 2 - index


def test_scope_filters_the_output_without_changing_prominence():
    image = np.zeros((9, 16), np.uint16)
    image[4, 3:13] = 6
    image[4, 3] = 10
    image[4, 12] = 7
    selection = np.zeros_like(image, dtype=np.uint8)
    selection[:, 10:] = 255
    spatial = frame([16, 9], "camera")
    tagged = ValuePacket(image, {"spatial": spatial})
    aligned = ValuePacket(selection, {"spatial": spatial})
    tool = block("h_maxima", 2)
    result = tool.execute({"image": tagged, "mask": aligned})
    assert result is not None, tool.error
    assert result.outputs["pixel_count"] == 0
    assert result.payloads["mask"]["spatial"] == spatial
    foreign = ValuePacket(selection, {"spatial": frame([16, 9], "other")})
    assert tool.execute({"image": tagged, "mask": foreign}) is None
    assert "coordinate frame" in tool.error


def test_invalid_footprints_layout_and_work_budget():
    image = np.zeros((6, 7), np.uint8)
    for tool, message in (
        (block("h_maxima", 0), "positive minimum height"),
        (block("h_minima", 1, kernel=2), "odd width and height"),
        (block("h_minima", 1, kernel=1), "active neighbor"),
    ):
        assert tool.execute({"image": image}) is None
        assert message in tool.error
    grayscale = block("h_maxima", 1)
    assert grayscale.execute({"image": np.dstack((image,) * 3)}) is None
    assert "grayscale" in grayscale.error
    assert grayscale.execute({"image": image.astype(float) * np.nan}) is None
    assert "finite" in grayscale.error
    bounded = block("h_minima", 1, kernel=31)
    assert bounded.execute({"image": np.zeros((410, 410), np.uint8)}) is None
    assert "work limit" in bounded.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_example_graph_counts_and_measures_both_plateau_kinds(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        source = graph.blocks["plate"].last_result.outputs["image"]
        for key, patch, expected_count in (
            ("peaks", np.s_[17:23], 108),
            ("basins", np.s_[50:55], 90),
        ):
            expected = np.zeros_like(source, dtype=np.uint8)
            expected[patch, 50:59] = expected[patch, 83:92] = 255
            result = graph.blocks[key].last_result
            np.testing.assert_array_equal(result.outputs["mask"], expected)
            assert result.outputs["pixel_count"] == expected_count
            assert graph.blocks[f"{key}_count"].last_result.outputs["count"] == 2
            assert bool(result.drawings) == (profile == "debug")
    finally:
        graph.close()
