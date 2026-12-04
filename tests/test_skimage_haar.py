"""Native Haar ordering, bounded sampling, and reusable ROI coordinates."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame

feature = pytest.importorskip("skimage.feature")
transform = pytest.importorskip("skimage.transform")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/haar_like_descriptors/haar_like_descriptors.json"
)


def tool(**parameters):
    return builtin_registry().create("skimage.haar_like_feature", parameters=parameters)


@pytest.mark.parametrize("limit", [3, 1024])
def test_coordinates_and_values_match_native_order(limit):
    pixels = np.random.default_rng(60).integers(2000, 50000, (13, 16), dtype=np.uint16)
    x, y, width, height = 3, 4, 6, 5
    block = tool(rectangle=[x, y, width, height], features_per_family=limit, feature_index=2)
    result = block.execute({"image": pixels})
    assert result is not None, block.error
    coordinates, families = feature.haar_like_feature_coord(width, height)
    integral = transform.integral_image(pixels[y : y + height, x : x + width])
    native = feature.haar_like_feature(integral, 0, 0, width, height)
    expected = []
    for family in dict.fromkeys(families):
        indices = np.flatnonzero(families == family)
        count = min(limit, len(indices))
        expected.extend(indices[np.linspace(0, len(indices) - 1, count, dtype=int)])
    layout = result.outputs["layout"]
    actual = layout["features"]
    np.testing.assert_array_equal(result.outputs["descriptor"], native[expected])
    assert result.outputs["value"] == native[expected[2]]
    for item, index in zip(actual, expected, strict=True):
        assert item["family"] == families[index]
        assert item["rectangles"] == [[x0, y0, x1, y1] for (y0, x0), (y1, x1) in coordinates[index]]
    assert len(result.drawings["Haar feature"].objects) == len(actual[2]["rectangles"])


def test_large_layout_is_bounded_and_can_replay_on_another_image(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("The full native coordinate bank must never be enumerated")

    monkeypatch.setattr(feature, "haar_like_feature_coord", unexpected)
    original = np.broadcast_to(np.arange(180, dtype=np.uint16), (132, 180))
    first = tool(features_per_family=5)
    result = first.execute({"image": original})
    assert result is not None, first.error
    assert result.outputs["count"] == 25
    copied = deepcopy(result.outputs["layout"])
    second = tool(family="type-4", features_per_family=1)
    other = second.execute({"image": original * 2, "layout": copied})
    assert other is not None, second.error
    assert other.outputs["layout"] == result.outputs["layout"]
    np.testing.assert_array_equal(
        other.outputs["descriptor"], np.array(result.outputs["descriptor"]) * 2
    )


def test_untrusted_rectangles_are_rejected_before_native_evaluation(monkeypatch):
    pixels = np.zeros((22, 23), dtype=np.uint8)
    block = tool(features_per_family=3)
    layout = deepcopy(block.execute({"image": pixels}).outputs["layout"])

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid coordinates reached the native detector")

    monkeypatch.setattr(feature, "haar_like_feature", unexpected)
    bad_shape = deepcopy(layout)
    bad_shape["features"][0]["rectangles"][1][2] += 1
    assert block.execute({"image": pixels, "layout": bad_shape}) is None
    assert "match their family's geometry" in block.error
    layout["features"][0]["rectangles"][0][0] = -1
    assert block.execute({"image": pixels, "layout": layout}) is None
    assert "outside its window" in block.error
    assert block.execute({"image": pixels[:, 2:], "layout": layout}) is None
    assert "must match the rectangle width and height" in block.error


def test_wired_rectangle_uses_source_grid_and_rejects_misalignment():
    pixels = np.arange(30 * 40, dtype=np.uint16).reshape(30, 40)
    region = {
        "model": "image_region_v1",
        "shape": "rectangle",
        "image_size": [40, 30],
        "rectangle": [12, 10, 8, 8],
    }
    inputs = {"image": ValuePacket(pixels, {"spatial": frame([40, 30], "panel")})}
    block = tool(family="type-2-x", features_per_family=4)
    inputs["region"] = ValuePacket(region, {"spatial": frame([40, 30], "panel")})
    result = block.execute(inputs)
    assert result is not None, block.error
    assert result.outputs["layout"]["window_size"] == [8, 8]
    inputs["region"] = ValuePacket(region, {"spatial": frame([40, 30], "other")})
    assert block.execute(inputs) is None
    assert "must use the source coordinate frame" in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_example_reuses_identical_layout_on_the_second_ramp(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks()), [
            (block.id, block.error) for block in graph.processing_blocks()
        ]
        first = graph.blocks["reference"].last_result.outputs
        second = graph.blocks["inspection"].last_result.outputs
        assert first["count"] == second["count"] == 8
        assert first["layout"] == second["layout"]
        assert second["value"] == 2 * first["value"]
        np.testing.assert_array_equal(second["descriptor"], np.array(first["descriptor"]) * 2)
    finally:
        graph.close()
