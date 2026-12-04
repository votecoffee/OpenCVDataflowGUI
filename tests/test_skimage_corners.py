"""Native corner responses, peak selection, and graph replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

feature = pytest.importorskip("skimage.feature")
PROJECT = (
    Path(__file__).resolve().parents[1] / "examples/skimage tools/corner_peaks/corner_peaks.json"
)


def tool(kind, **parameters):
    return builtin_registry().create(f"skimage.{kind}", parameters=parameters)


def test_signed_corner_maps_match_native_inside_selection():
    pixels = np.full((25, 39), 28700, dtype=np.uint16)
    pixels[7:20, 10:23] = 4400
    mask = np.zeros_like(pixels, dtype=np.uint8)
    mask[4:22, 5:27] = 255
    use = mask != 0
    values = pixels.astype(np.float64)
    foerstner = tool("corner_foerstner", sigma=1.7, minimum_roundness=0.48)
    actual = foerstner.execute({"image": pixels, "mask": mask})
    assert actual is not None, foerstner.error
    weight, roundness = feature.corner_foerstner(values, sigma=1.7)
    np.testing.assert_array_equal(actual.outputs["weight"], np.where(use, weight, 0))
    np.testing.assert_array_equal(actual.outputs["roundness"], np.where(use, roundness, 0))
    np.testing.assert_array_equal(
        actual.outputs["candidates"],
        255 * (use & (roundness >= 0.48) & (weight > 0)),
    )
    kitchen = tool("corner_kitchen_rosenfeld", border="constant", border_value=17000)
    actual = kitchen.execute({"image": pixels, "mask": mask})
    assert actual is not None, kitchen.error
    expected = feature.corner_kitchen_rosenfeld(values, mode="constant", cval=17000)
    np.testing.assert_array_equal(actual.outputs["response"], np.where(use, expected, 0))


def test_peak_selection_preserves_sparse_ids_scores_and_frame():
    values = np.zeros((25, 39), dtype=np.float32)
    values[5, 5], values[8, 10], values[10, 15] = 12, 14, 15
    values[7, 20], values[16, 28], values[0, 29] = 40, 30, 99
    labels = np.full(values.shape, -1, dtype=np.int32)
    labels[2:20, 2:18] = 9
    labels[:22, 19:35] = 2_000_000_000
    mask = np.full(values.shape, 255, dtype=np.uint8)
    mask[10, 15] = 0
    spatial = frame([39, 25], "response")
    ticket = TicketClock().issue("fixture")
    detector = tool(
        "peak_local_max",
        min_distance=2,
        border_mode="per_axis",
        border_axes=[0, 1],
        peaks_per_label=1,
        use_relative_threshold=True,
        threshold_rel=0.1,
    )
    inputs = {
        "image": ValuePacket(values, {"spatial": spatial, "ticket": ticket}),
        "labels": ValuePacket(labels, {"spatial": spatial}),
        "mask": mask,
    }
    result = detector.execute(inputs)
    assert result is not None, detector.error
    dense = np.where(labels == 9, 1, np.where(labels > 9, 2, 0)).astype(np.int32)
    dense[mask == 0] = 0
    reference = feature.peak_local_max(
        values,
        min_distance=2,
        exclude_border=(1, 0),
        threshold_rel=0.1,
        labels=dense,
        num_peaks_per_label=1,
    )
    assert sorted(map(tuple, result.outputs["points"])) == sorted(map(tuple, reference[:, ::-1]))
    assert result.outputs["peaks"] == [
        {"point": [20, 7], "score": 40.0, "label": 2_000_000_000},
        {"point": [10, 8], "score": 14.0, "label": 9},
    ]
    assert result.payloads["mask"]["spatial"] == spatial
    assert result.payloads["peaks"]["ticket"] == ticket
    assert int(np.count_nonzero(result.outputs["mask"])) == 2
    inputs["labels"] = ValuePacket(labels, {"spatial": frame([39, 25], "another_frame")})
    assert detector.execute(inputs) is None
    assert "share the response image grid" in detector.error


def test_custom_footprint_and_distance_match_native():
    values = np.random.default_rng(56).random((31, 22))
    footprint = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    detector = tool(
        "peak_local_max",
        footprint="custom",
        custom_footprint=footprint,
        maximum_peaks=12,
        distance_norm="custom",
        p_norm=1.4,
        min_distance=3,
        border_mode="include",
        use_absolute_threshold=True,
        threshold_abs=0.75,
    )
    result = detector.execute({"image": values})
    assert result is not None, detector.error
    expected = feature.peak_local_max(
        values,
        footprint=np.array(footprint, dtype=bool),
        num_peaks=12,
        p_norm=1.4,
        min_distance=3,
        threshold_abs=0.75,
        exclude_border=False,
    )
    np.testing.assert_array_equal(result.outputs["points"], expected[:, ::-1])
    detector.parameters["custom_footprint"] = [[0]]
    assert detector.execute({"image": values}) is None
    assert "center must be 1" in detector.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_corner_graph_recovers_drawn_pixel_centers(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks()), [
            (block.id, block.error) for block in graph.processing_blocks()
        ]
        bright = [[18, 33], [64, 33], [18, 79], [64, 79]]
        dark = [[94, 20], [145, 20], [94, 72], [145, 72]]
        first = graph.blocks["foerstner_peaks"].last_result
        second = graph.blocks["kitchen_peaks"].last_result
        assert first.outputs["points"] == bright + dark
        assert second.outputs["points"] == dark
        if profile == "debug":
            assert len(first.drawings["local peaks"].objects) == 8
    finally:
        graph.close()
