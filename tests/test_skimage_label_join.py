"""Verify spatial expansion, sparse join mappings, and saved-project behavior."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock, ticket_key

segmentation = pytest.importorskip("skimage.segmentation")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "skimage tools"
    / "label_expansion_join"
    / "label_expansion_join.json"
)


def tool(name, **parameters):
    return builtin_registry().create("skimage." + name, parameters=parameters)


def test_expansion_matches_native_anisotropic_distances_and_exact_tie():
    labels = np.zeros((13, 17), np.int32)
    labels[6, 4], labels[6, 12] = 7, 2**31 - 1
    block = tool("expand_labels", distance=5.0, spacing_y=2.0)
    result = block.execute({"labels": labels})
    assert result is not None, block.error
    expected = segmentation.expand_labels(labels, distance=5.0, spacing=(2.0, 1.0))
    out = result.outputs["labels"]
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(result.outputs["added_mask"], ((out != 0) & (labels == 0)) * 255)
    assert out[6, 8] in (7, 2**31 - 1)
    assert out[3, 4] == 0
    assert out[4, 4] == 7


def test_expansion_uses_outside_seed_preserves_excluded_pixel_and_retains_metadata():
    labels = np.zeros((9, 11), np.int16)
    labels[4, 2] = -25
    labels[4, 4] = -1
    labels[4, 8] = 31
    mask = np.zeros(labels.shape, np.uint8)
    mask[4, 4:8] = 255
    spatial = frame([11, 9], "camera")
    ticket = TicketClock().issue("camera")
    region = {
        "model": "image_region_v1",
        "image_size": [11, 9],
        "shape": "rectangle",
        "rectangle": [4, 4, 3, 2],
        "coordinate_context": spatial,
    }
    result = tool("expand_labels", distance=4).execute(
        {
            "labels": ValuePacket(labels, {"spatial": spatial, "ticket": ticket}),
            "mask": ValuePacket(mask, {"spatial": spatial}),
            "region": region,
        }
    )
    assert result is not None
    output = result.outputs["labels"]
    assert output[4, 4] == -1 and output[4, 6] == 31
    assert output[4, 7] == 0
    assert output[4, 5] in (-25, 31)
    assert np.count_nonzero(result.outputs["added_mask"]) == 2
    for name in ("labels", "added_mask"):
        assert result.payloads[name]["spatial"] == spatial
        assert ticket_key(result.payloads[name]["ticket"]) == ticket_key(ticket)


def test_zero_class_expands_and_all_background_stays_empty():
    labels = np.full((5, 7), -1, np.int32)
    labels[2, 3] = 0
    block = tool("expand_labels", background_label=-1)
    result = block.execute({"labels": labels})
    assert result is not None, block.error
    assert np.count_nonzero(result.outputs["added_mask"]) == 4
    assert result.outputs["labels"][2, 4] == 0
    empty = block.execute({"labels": np.full((5, 7), -1, np.int32)})
    assert not empty.outputs["added_mask"].any()


def test_join_matches_native_refinement_and_inverse_maps():
    a = np.array([[0, 0, 1, 1], [0, 2, 1, 1], [2, 2, 2, 1]], np.int32)
    b = np.array([[0, 1, 1, 0], [0, 1, 1, 0], [0, 1, 1, 1]], np.int32)
    expected, map_a, map_b = segmentation.join_segmentations(a, b, return_mapping=True)
    block = tool("join_segmentations")
    result = block.execute({"labels_a": a, "labels_b": b})
    assert result is not None, block.error
    np.testing.assert_array_equal(result.outputs["labels"], expected)
    assert result.outputs["map_to_a"] == np.stack((map_a.in_values, map_a.out_values), 1).tolist()
    assert result.outputs["map_to_b"] == np.stack((map_b.in_values, map_b.out_values), 1).tolist()
    block.parameters["return_mapping"] = False
    without = block.execute({"labels_a": a, "labels_b": b})
    assert without is not None, block.error
    np.testing.assert_array_equal(without.outputs["labels"], expected)
    assert without.outputs["map_to_a"] is without.outputs["map_to_b"] is NO_VALUE


def test_join_sparse_signed_ids_exclusions_and_custom_background():
    a = np.array([[-10, 0, -1, -(2**31)], [2**31 - 1, 9, 0, -10]], np.int32)
    b = np.array([[13, 13, 7, 2**31 - 1], [-(2**31), -1, 5, 13]], np.int32)
    block = tool("join_segmentations", background_a=-10, background_b=13)
    result = block.execute({"labels_a": a, "labels_b": b})
    assert result is not None, block.error
    j = np.asarray(result.outputs["labels"])
    active = (a != -1) & (b != -1)
    assert (j[~active] == -1).all()
    lookup_a = dict(result.outputs["map_to_a"])
    lookup_b = dict(result.outputs["map_to_b"])
    assert lookup_a[0] == -10 and lookup_b[0] == 13
    np.testing.assert_array_equal(np.vectorize(lookup_a.__getitem__)(j[active]), a[active])
    np.testing.assert_array_equal(np.vectorize(lookup_b.__getitem__)(j[active]), b[active])
    np.testing.assert_array_equal(np.unique(j), np.arange(-1, 5))
    assert j[0, 1] != j[1, 2]


def test_join_checks_equal_grid_and_ticket_and_keeps_primary_payload():
    a = np.arange(6, dtype=np.uint16).reshape(2, 3)
    b = np.ones((2, 3), np.uint16)
    spatial = frame([3, 2], "source")
    clock = TicketClock()
    ticket_a, ticket_b = clock.issue("camera"), clock.issue("camera")
    first = ValuePacket(a, {"spatial": spatial, "ticket": ticket_a})
    second = ValuePacket(b, {"spatial": frame([3, 2], "other"), "ticket": ticket_a})
    block = tool("join_segmentations")
    assert block.execute({"labels_a": first, "labels_b": second}) is None
    assert "coordinate frame" in block.error
    assert block.execute({"labels_a": first, "labels_b": b[:, :2]}) is None
    assert "matching dimensions" in block.error
    second = ValuePacket(b, {"spatial": spatial, "ticket": ticket_b})
    assert block.execute({"labels_a": first, "labels_b": second}) is None
    assert "different tickets" in block.error
    aligned = tool("join_segmentations", alignment="pixel_grid")
    result = aligned.execute({"labels_a": first, "labels_b": second})
    assert result is not None, aligned.error
    assert result.payloads["labels"]["spatial"] == spatial
    assert ticket_key(result.payloads["labels"]["ticket"]) == ticket_key(ticket_a)


def test_too_many_joined_pairs_are_rejected_before_native_join(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Excessive joined ID count reached the native solver")

    monkeypatch.setattr(segmentation, "join_segmentations", unexpected)
    a, b = np.indices((101, 101), dtype=np.int32) + 1
    block = tool("join_segmentations")
    assert block.execute({"labels_a": a, "labels_b": b}) is None
    assert "10,000 joined foreground IDs" in block.error
    excluded = np.full(a.shape, -1, np.int32)
    result = block.execute({"labels_a": a, "labels_b": excluded})
    assert result is not None, block.error
    assert np.all(result.outputs["labels"] == -1)
    assert result.outputs["map_to_a"] == result.outputs["map_to_b"] == []


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_example_grows_and_measures_the_six_joined_regions(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        grown = graph.blocks["grow"].last_result.outputs
        assert np.count_nonzero(grown["added_mask"]) == 107
        tie = grown["labels"][29, 36]
        joined = graph.blocks["join"].last_result.outputs
        map_a = dict(joined["map_to_a"])
        map_b = dict(joined["map_to_b"])
        items = graph.blocks["measure"].last_result.outputs["collection"]["items"]
        areas = {(map_a[i["id"]], map_b[i["id"]]): i["metrics"]["area"] for i in items}
        assert areas == {
            (0, 501): 164,
            (0, 55000): 189,
            (7, 501): 33 + int(tie == 7),
            (62000, 501): 33 + int(tie == 62000),
            (7, 55000): 21,
            (62000, 55000): 21,
        }
    finally:
        graph.close()
