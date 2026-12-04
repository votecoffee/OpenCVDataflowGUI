"""Native dense DAISY parity, descriptor contracts, and matching replay."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

feature = pytest.importorskip("skimage.feature")
util = pytest.importorskip("skimage.util")
PROJECT = (
    Path(__file__).resolve().parents[1] / "examples/skimage tools/dense_daisy/dense_daisy.json"
)


def tool(**parameters):
    return builtin_registry().create("skimage.daisy", parameters=parameters)


@pytest.mark.parametrize("normalization", ["l1", "l2", "daisy", "off"])
def test_dense_rows_match_native_and_preserve_selected_grid_indices(normalization):
    pixels = np.random.default_rng(61).integers(2000, 46000, (46, 64), dtype=np.uint16)
    mask = np.zeros(pixels.shape, dtype=np.uint8)
    mask[12:38, 14:57] = 255
    spatial = frame([64, 46], "panel")
    ticket = TicketClock().issue("fixture")
    step, radius = 7, 7
    block = tool(
        step=step,
        histograms=5,
        orientations=6,
        ring_radii=[3, radius],
        ring_sigmas=[0.9, 2.1],
        normalization=normalization,
        show_histograms=True,
    )
    result = block.execute(
        {
            "image": ValuePacket(pixels, {"spatial": spatial, "ticket": ticket}),
            "mask": mask,
        }
    )
    assert result is not None, block.error
    expected = feature.daisy(
        util.img_as_float32(pixels),
        step=step,
        histograms=5,
        orientations=6,
        ring_radii=[3, radius],
        sigmas=[0.9, 2.1, 2.1],
        normalization=normalization,
    )
    rows, columns = expected.shape[:2]
    ys, xs = (radius + np.arange(n) * step for n in (rows, columns))
    keep = mask[np.ix_(ys, xs)] != 0
    record = result.outputs["features"]
    assert record["algorithm"] == "DAISY-skimage"
    assert record["descriptor_size"] == 66
    assert record["grid"] == {"origin": [radius, radius], "step": step, "shape": [rows, columns]}
    np.testing.assert_array_equal(record["descriptors"], expected[keep])
    assert [key["source_index"] for key in record["keypoints"]] == np.flatnonzero(keep).tolist()
    assert result.payloads["features"]["ticket"] == ticket
    assert result.payloads["features"]["spatial"] == spatial
    assert "DAISY histograms" in result.drawings


def test_flat_raw_image_can_show_effective_histogram_support():
    pixels = np.zeros((36, 41), dtype=np.uint8)
    block = tool(radius=4, normalization="off", ring_sigmas=[0, 0], show_histograms=True)
    result = block.execute({"image": pixels})
    assert result is not None, block.error
    assert np.count_nonzero(result.outputs["features"]["descriptors"]) == 0
    assert len(result.drawings["DAISY histograms"].objects) == 17


def test_grid_and_histogram_work_are_bounded_before_native_call(monkeypatch):
    pixels = np.zeros((86, 94), dtype=np.uint8)

    def unexpected(*args, **kwargs):
        pytest.fail("Native DAISY ran despite invalid input")

    monkeypatch.setattr(feature, "daisy", unexpected)
    block = tool(radius=5, step=1)
    assert block.execute({"image": pixels}) is None
    assert "output grid exceeds" in block.error
    monkeypatch.setattr("opencv_dataflow.skimage_daisy._MAX_WORKSPACE_VALUES", 1)
    block = tool()
    assert block.execute({"image": pixels}) is None
    assert "workspace exceeds" in block.error
    block = tool(ring_radii=[4, 8], ring_sigmas=[2])
    assert block.execute({"image": pixels}) is None
    assert "one sigma per" in block.error


def test_radius_matcher_distinguishes_backend_and_settings():
    image = np.random.default_rng(61).integers(0, 256, (34, 37), dtype=np.uint8)
    descriptor = tool(radius=4)
    result = descriptor.execute({"image": image})
    assert result is not None, descriptor.error
    a = result.outputs["features"]
    matcher = builtin_registry().create(
        "inspect.match_descriptor_radius", parameters={"max_distance": 0}
    )
    assert matcher.execute({"query": a, "train": a}).outputs["count"] == len(a["keypoints"])
    b = deepcopy(a)
    b["algorithm"] = "DAISY"
    assert matcher.execute({"query": a, "train": b}) is None
    assert "same descriptor family" in matcher.error
    b["algorithm"] = a["algorithm"]
    b["descriptor_settings"]["normalization"] = "l2"
    assert matcher.execute({"query": a, "train": b}) is None
    assert "same descriptor family and settings" in matcher.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_pair_matches_all_known_grid_displacements(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        evaluation = graph.blocks["evaluate"].last_result
        assert evaluation is not None and evaluation.passed, graph.blocks["evaluate"].error
        operating = evaluation.outputs["metrics"]["operating"]
        assert operating["true_positives"] == 63
        assert operating["precision"] == operating["recall"] == 1
        match = graph.blocks["match"].last_result.outputs["matches"]
        displacement = np.asarray(match["train_points"]) - np.asarray(match["query_points"])
        np.testing.assert_array_equal(displacement, np.tile([12, 12], (63, 1)))
    finally:
        graph.close()
