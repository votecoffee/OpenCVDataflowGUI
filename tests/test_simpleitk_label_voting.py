"""Verify exact medical votes, tie and majority rules, and the saved MRI example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def vote(**parameters):
    return builtin_registry().create("sitk.label_vote", parameters=parameters)


def pixels(result, name):
    return sitk.GetArrayFromImage(result.outputs[name].image)


def test_default_plurality_matches_native_and_reports_local_support():
    arrays = [
        np.array([[0, 1, 5, 8]], np.uint8),
        np.array([[0, 2, 5, 9]], np.uint8),
        np.array([[0, 1, 5, 10]], np.uint8),
    ]
    maps = [sitk.GetImageFromArray(array) for array in arrays]
    for native in maps:
        native.SetOrigin((7.1, 2.3))
        native.SetSpacing((1.4, 1.7))
        native.SetDirection((0.0, -1.0, 1.0, 0.0))
    maps[0].SetMetaData("provenance", "first voter")
    op = sitk.LabelVotingImageFilter()
    op.SetLabelForUndecidedPixels(55)
    expected = sitk.GetArrayFromImage(op.Execute(maps))
    tool = vote(undecided_label=55)
    result = tool.execute(dict(zip(("labels", "labels_b", "labels_c"), map(MedicalImage, maps))))
    assert tool.state == "pass", tool.error
    np.testing.assert_array_equal(pixels(result, "image"), expected)
    np.testing.assert_allclose(pixels(result, "agreement"), [[1, 2 / 3, 1, 1 / 3]])
    np.testing.assert_array_equal(pixels(result, "disagreement"), [[0, 1, 0, 1]])
    np.testing.assert_array_equal(pixels(result, "unresolved"), [[0, 0, 0, 1]])
    assert result.outputs["disagreement_count"] == 2
    for name in ("image", "agreement", "disagreement", "unresolved"):
        output = result.outputs[name].image
        assert same_geometry(maps[0], output, tolerance=0)
        assert output.GetMetaData("provenance") == "first voter"


def test_unique_plurality_without_majority_and_tied_order_never_pick_a_loser():
    rows = np.array([[9, 5, 10], [8, 9, 11], [8, 5, 12], [7, 4, 11], [6, 9, 12]], np.uint8)
    inputs = {
        name: MedicalImage(sitk.GetImageFromArray(row[None, :]))
        for name, row in zip(("labels", "labels_b", "labels_c", "labels_d", "labels_e"), rows)
    }
    plurality = vote(tie_break="input_order").execute(inputs)
    majority = vote(mode="majority", tie_break="input_order").execute(inputs)
    np.testing.assert_array_equal(pixels(plurality, "image"), [[8, 5, 11]])
    np.testing.assert_array_equal(pixels(plurality, "unresolved"), [[0, 0, 0]])
    np.testing.assert_array_equal(pixels(majority, "image"), [[0, 0, 0]])
    np.testing.assert_array_equal(pixels(majority, "unresolved"), [[1, 1, 1]])
    np.testing.assert_allclose(pixels(majority, "agreement"), [[0.4, 0.4, 0.4]])
    assert plurality.outputs["info"]["tied_count"] == majority.outputs["info"]["tied_count"] == 2


def test_sparse_uint64_votes_and_large_undecided_id_are_exact():
    high = 2**64 - 1
    a = MedicalImage(sitk.GetImageFromArray(np.array([[high, high - 1, 45]], np.uint64)))
    b = MedicalImage(sitk.GetImageFromArray(np.array([[high, high, 45]], np.uint64)))
    c = MedicalImage(sitk.GetImageFromArray(np.array([[0, 0, 36]], np.uint8)))
    result = vote(undecided_label=high - 2).execute({"labels": a, "labels_b": b, "labels_c": c})
    np.testing.assert_array_equal(
        pixels(result, "image"), np.array([[high, high - 2, 45]], np.uint64)
    )
    np.testing.assert_array_equal(pixels(result, "unresolved"), [[0, 1, 0]])
    assert result.outputs["image"].image.GetPixelID() == sitk.sitkUInt64


def test_reused_reference_needs_exact_registration_and_representable_ids():
    a = MedicalImage(sitk.GetImageFromArray(np.array([[1, 7]], np.uint8)))
    b = MedicalImage(sitk.GetImageFromArray(np.array([[1, 11]], np.int16)))
    clock = TicketClock()
    inputs = {
        "labels": ValuePacket(a, {"ticket": clock.issue("reader", "fixed", "mri")}),
        "labels_b": ValuePacket(b, {"ticket": clock.issue("reader", "fixed", "template")}),
    }
    strict = vote()
    assert strict.execute(inputs) is None
    assert "different tickets" in strict.error
    tool = vote(input_alignment="physical_grid")
    result = tool.execute(inputs)
    assert result.payloads["image"]["ticket"]["value"] == "mri"
    np.testing.assert_array_equal(pixels(result, "image"), [[1, 0]])
    b.image[1, 0] = -9
    assert tool.execute(inputs) is None
    assert "first map's pixel type" in tool.error
    b.image.SetOrigin((0.1, 0))
    assert tool.execute(inputs) is None
    assert "exact label grid" in tool.error
    assert not tool.current_emissions


def test_saved_mri_votes_and_reviews_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    path = tmp_path / "label-voting.json"
    graph = Graph.load(root / "label_voting/hippocampus_001.json", registry)
    try:
        graph.save(path)
    finally:
        graph.close()
    graph = Graph.load(path, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        vote_result = graph.blocks["vote"].last_result
        assert vote_result.outputs["disagreement_count"] == 2166
        assert vote_result.outputs["info"]["unresolved_count"] == 66
        assert np.count_nonzero(pixels(vote_result, "unresolved")) == 66
        assert np.count_nonzero(pixels(vote_result, "disagreement")) == 2166
        for node, count in (("consensus_review", 106), ("disagreement_review", 144)):
            result = graph.blocks[node].last_result.outputs
            assert result["plane"]["center_xyz"] == [-18, -26, 15]
            assert np.count_nonzero(result["mask"]) == count
        a, b = (
            graph.blocks[n].last_result.outputs["metrics"]["dice"]
            for n in ("single_overlap", "fused_overlap")
        )
        assert a == pytest.approx(0.80589, abs=0.00001)
        assert b == pytest.approx(0.83327, abs=0.00001)
    finally:
        graph.close()
