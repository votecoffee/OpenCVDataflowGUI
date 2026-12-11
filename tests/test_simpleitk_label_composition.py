"""Verify exact medical label composition and its saved MRI example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def compose(**parameters):
    return builtin_registry().create("sitk.label_compose", parameters=parameters)


def pixels(result, name):
    return sitk.GetArrayFromImage(result.outputs[name].image)


@pytest.mark.parametrize(
    "policy,output,passed",
    [
        ("fail", [6, 1, 0, 3, 0, 0, 0], False),
        ("background", [6, 1, 0, 3, 0, 0, 0], True),
        ("first_input", [6, 1, 2, 3, 0, 4, 0], True),
        ("last_input", [6, 1, 2, 3, 0, 5, 0], True),
    ],
)
def test_overlap_is_distinct_from_conflict_and_honors_policy(policy, output, passed):
    batches = [[0, 1, 2, 3, 0, 4, 0], [6, 1, 3, 0, 0, 5, 0], [0, 1, 2, 3, 0, 0, 0]]
    inputs = {
        name: MedicalImage(sitk.GetImageFromArray(np.array([row], np.uint8)))
        for name, row in zip(("labels", "labels_b", "labels_c"), batches, strict=True)
    }
    tool = compose(conflict_policy=policy)
    result = tool.execute(inputs)
    assert result.passed is passed
    assert tool.state == ("pass" if passed else "fail")
    if not passed:
        assert result.fail_reasons[0]["code"] == "medical_label_conflict"
    np.testing.assert_array_equal(pixels(result, "image"), [output])
    np.testing.assert_array_equal(pixels(result, "overlap"), [[0, 1, 1, 1, 0, 1, 0]])
    np.testing.assert_array_equal(pixels(result, "conflict"), [[0, 0, 1, 0, 0, 1, 0]])
    assert result.outputs["info"]["overlap_count"] == 4
    assert result.outputs["conflict_count"] == 2


def test_exact_uint64_labels_and_binary_assignments_preserve_source_metadata():
    high = 2**64 - 1
    a = sitk.GetImageFromArray(np.array([[0, high, 0, high]], np.uint64))
    b = sitk.GetImageFromArray(np.array([[-2, 2, 0, 0]], np.int16))
    a.SetOrigin((2, 5))
    a.SetSpacing((0.7, 1.3))
    a.SetDirection((0.0, -1.0, 1.0, 0.0))
    a.SetMetaData("fixture", "calibrated composition")
    b.CopyInformation(a)
    clock = TicketClock()
    inputs = {
        "labels": ValuePacket(MedicalImage(a), {"ticket": clock.issue("source", "fixed", "case")}),
        "labels_b": MedicalImage(b),
    }
    tool = compose(foreground_labels={"labels_b": high - 1}, conflict_policy="first_input")
    result = tool.execute(inputs)
    assert tool.state == "pass", tool.error
    np.testing.assert_array_equal(
        pixels(result, "image"), np.array([[high - 1, high, 0, high]], np.uint64)
    )
    np.testing.assert_array_equal(pixels(result, "conflict"), [[0, 1, 0, 0]])
    assert result.outputs["image"].image.GetPixelID() == sitk.sitkUInt64
    assert result.payloads["image"]["ticket"]["value"] == "case"
    for name in ("image", "overlap", "conflict"):
        assert same_geometry(result.outputs[name].image, a, tolerance=0)
        assert result.outputs[name].image.GetMetaData("fixture") == "calibrated composition"


def test_registered_reference_can_use_nonzero_background_and_separate_ticket():
    a = MedicalImage(sitk.GetImageFromArray(np.array([[5, 8, 5]], np.uint8)))
    b = MedicalImage(sitk.GetImageFromArray(np.array([[0, 5, 9]], np.int16)))
    clock = TicketClock()
    inputs = {
        "labels": ValuePacket(a, {"ticket": clock.issue("reader", "fixed", "live")}),
        "labels_b": ValuePacket(b, {"ticket": clock.issue("reader", "fixed", "reference")}),
    }
    strict = compose(background_label=5)
    assert strict.execute(inputs) is None
    assert "different tickets" in strict.error
    tool = compose(background_label=5, input_alignment="physical_grid")
    result = tool.execute(inputs)
    assert tool.state == "pass", tool.error
    np.testing.assert_array_equal(pixels(result, "image"), [[0, 8, 9]])
    assert result.outputs["info"]["foreground_count"] == 3
    b.image.SetOrigin((0.1, 0))
    assert tool.execute(inputs) is None
    assert "exact label grid" in tool.error


def test_invalid_ids_fail_before_casting():
    a = MedicalImage(sitk.GetImageFromArray(np.array([[1, 5]], np.uint8)))
    b = MedicalImage(sitk.GetImageFromArray(np.array([[1, 999]], np.uint16)))
    inputs = {"labels": a, "labels_b": b}
    tool = compose()
    assert tool.execute(inputs) is None
    assert "fit the first map's pixel type" in tool.error
    assigned = compose(foreground_labels={"labels_b": 300})
    assert assigned.execute(inputs) is None
    assert "Assigned ID must fit" in assigned.error
    cleared = compose(foreground_labels={"labels_b": 0})
    assert cleared.execute(inputs) is None
    assert "nonbackground integer labels" in cleared.error


def test_saved_mri_reconstructs_labels_and_reviews_conflicts_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    path = tmp_path / "label-composition.json"
    graph = Graph.load(root / "label_composition/hippocampus_001.json", registry)
    try:
        graph.save(path)
    finally:
        graph.close()
    graph = Graph.load(path, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.set_run_profile("balanced")
        graph.filmstrip_enabled = True
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        truth = graph.blocks["truth"].last_result.outputs["image"].image
        clean = graph.blocks["clean"].last_result
        shifted = graph.blocks["prioritize"].last_result
        np.testing.assert_array_equal(pixels(clean, "image"), sitk.GetArrayFromImage(truth))
        assert clean.outputs["conflict_count"] == 0
        assert shifted.outputs["conflict_count"] == 393
        assert shifted.outputs["info"]["foreground_count"] == 2555
        conflict = pixels(shifted, "conflict") != 0
        np.testing.assert_array_equal(pixels(shifted, "image")[conflict], 1)
        review = graph.blocks["review_conflict"].last_result.outputs
        assert review["plane"]["center_xyz"] == [-18, -26, 15]
        assert np.count_nonzero(review["mask"]) == 55
        composer = graph.blocks["prioritize"]
        composer.parameters["conflict_policy"] = "fail"
        graph.run()
        assert composer.state == "fail"
        failed = composer.last_result
        assert failed.fail_reasons[0]["code"] == "medical_label_conflict"
        np.testing.assert_array_equal(pixels(failed, "conflict"), conflict)
        np.testing.assert_array_equal(pixels(failed, "image")[conflict], 0)
        rows = graph.filmstrip.snapshot()
        assert rows[-1]["state"] == "fail" and rows[-1]["override"].thumbnail
    finally:
        graph.close()
