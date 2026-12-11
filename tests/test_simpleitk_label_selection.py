"""Check label preservation, missing IDs, ROI behavior and the MRI example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def select(**parameters):
    return builtin_registry().create("sitk.label_select", parameters=parameters)


def test_roi_and_missing_ids_keep_partial_selection_and_signed_background():
    values = np.array([[-3, 26, -1], [19, 26, -3]], np.int16)
    labels = sitk.GetImageFromArray(values)
    labels.SetOrigin((3, 5))
    labels.SetSpacing((0.8, 1.3))
    labels.SetDirection((0.0, -1.0, 1.0, 0.0))
    labels.SetMetaData("archive", "calibrated fixture")
    mask = sitk.GetImageFromArray(np.array([[1, -4, 1], [0, 0, 1]], np.int8))
    mask.CopyInformation(labels)
    payload = TicketClock().issue("reader", "fixed", "ticket-a")
    tool = select(background_label=-1, label_ids=[26, 19, 70_000], require_all_labels=True)
    result = tool.execute(
        {
            "labels": ValuePacket(MedicalImage(labels), {"ticket": payload}),
            "mask": MedicalImage(mask),
        }
    )
    assert tool.state == "fail", tool.error
    assert result.fail_reasons[0]["code"] == "missing_medical_labels"
    assert result.outputs["info"]["missing_label_ids"] == [19, 70_000]
    assert result.outputs["info"]["requested_counts"] == [
        {"id": 19, "count": 0},
        {"id": 26, "count": 1},
        {"id": 70_000, "count": 0},
    ]
    assert result.outputs["count"] == 1
    selected, binary = (result.outputs[key].image for key in ("image", "mask"))
    for image in (selected, binary):
        assert same_geometry(labels, image, tolerance=0)
        assert image.GetMetaData("archive") == "calibrated fixture"
    assert selected.GetPixelID() == sitk.sitkInt16 and binary.GetPixelID() == sitk.sitkUInt8
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), [[-1, 26, -1], [-1, -1, -1]])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(binary), [[0, 1, 0], [0, 0, 0]])
    assert result.payloads["mask"]["ticket"]["value"] == "ticket-a"
    np.testing.assert_array_equal(sitk.GetArrayFromImage(labels), values)


@pytest.mark.parametrize("mode,expected", [("include", [0, 1, 0, 0]), ("exclude", [0, 0, 1, 1])])
def test_uint64_ids_remain_exact_on_include_and_exclude(mode, expected):
    high = 2**64 - 1
    row = np.array([[0, high, high - 1, 2**53 + 1]], np.uint64)
    tool = select(label_ids=[high], mode=mode)
    result = tool.execute({"labels": MedicalImage(sitk.GetImageFromArray(row))})
    assert tool.state == "pass", tool.error
    array = sitk.GetArrayFromImage(result.outputs["image"].image)
    np.testing.assert_array_equal(array, row * np.array([expected], dtype=np.uint64))
    assert array.dtype == np.uint64
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["mask"].image), [expected])
    assert result.outputs["info"]["requested_counts"] == [{"id": high, "count": 1}]


def test_empty_list_keeps_all_foreground_on_explicitly_reused_mask_grid():
    values = np.array([[9, 5, 4], [0, 5, 9]], dtype=np.uint8)
    image = MedicalImage(sitk.GetImageFromArray(values))
    mask = MedicalImage(sitk.GetImageFromArray(np.array([[0, 1, 1], [1, 0, 1]], np.uint8)))
    clock = TicketClock()
    packets = {
        "labels": ValuePacket(image, {"ticket": clock.issue("labels", "fixed", "mri")}),
        "mask": ValuePacket(mask, {"ticket": clock.issue("mask", "fixed", "template")}),
    }
    strict = select(background_label=5)
    assert strict.execute(packets) is None
    assert "different tickets" in strict.error
    tool = select(background_label=5, input_alignment="physical_grid")
    result = tool.execute(packets)
    assert tool.state == "pass", tool.error
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result.outputs["mask"].image), [[0, 0, 1], [1, 0, 1]]
    )
    assert result.outputs["count"] == 3
    assert not result.outputs["info"]["missing_label_ids"]


def test_background_out_of_pixel_range_is_rejected():
    tool = select(background_label=-1)
    source = MedicalImage(sitk.Image(4, 4, sitk.sitkUInt8))
    assert tool.execute({"labels": source}) is None
    assert "fit the input label type" in tool.error
    assert not tool.current_emissions


def test_mri_project_isolates_both_expert_regions_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    copy = tmp_path / "selection.json"
    graph = Graph.load(root / "label_selection/hippocampus_001.json", registry)
    try:
        graph.save(copy)
    finally:
        graph.close()
    graph = Graph.load(copy, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        retained = []
        for name, want, label in (("anterior", 1324, 1), ("posterior", 1624, 2)):
            out = graph.blocks[name].last_result.outputs
            assert out["count"] == want
            assert np.unique(sitk.GetArrayFromImage(out["image"].image)).tolist() == [0, label]
            retained.append(sitk.GetArrayFromImage(out["mask"].image))
        expert = graph.blocks["truth"].last_result.outputs["image"].image
        np.testing.assert_array_equal(sum(retained), sitk.GetArrayFromImage(expert) != 0)
        for name, want in (("show_anterior", 129), ("show_posterior", 105)):
            review = graph.blocks[name].last_result.outputs
            assert review["plane"]["center_xyz"] == [-18, -26, 15]
            assert np.count_nonzero(review["mask"]) == want
    finally:
        graph.close()
