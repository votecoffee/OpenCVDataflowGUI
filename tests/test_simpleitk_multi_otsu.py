"""Verify native thresholds, masked application and the saved MRI example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def multi_otsu(**parameters):
    return builtin_registry().create("sitk.multi_otsu", parameters=parameters)


def test_calibrated_3d_labels_match_native_midpoint_and_valley_options():
    samples = np.resize(np.array([-12, -10, -9, 11, 16, 47, 48], np.float32), (3, 4, 5))
    image = sitk.GetImageFromArray(samples)
    image.SetOrigin((2, 3, 4))
    image.SetSpacing((0.9, 1.4, 2.0))
    image.SetDirection((0.0, -1.0, 0, 1, 0, 0, 0, 0, 1))
    image.SetMetaData("fixture", "three intensity bands")
    native = sitk.OtsuMultipleThresholdsImageFilter()
    native.SetNumberOfThresholds(2)
    native.SetNumberOfHistogramBins(32)
    native.SetValleyEmphasis(True)
    native.SetReturnBinMidpoint(True)
    native.SetLabelOffset(7)
    expected = sitk.GetArrayFromImage(native.Execute(image))

    block = multi_otsu(bins=32, label_offset=7, valley_emphasis=True, return_bin_midpoint=True)
    result = block.execute({"image": MedicalImage(image)})
    assert block.state == "pass", block.error
    assert result.outputs["thresholds"] == list(native.GetThresholds())
    output = result.outputs["image"].image
    assert output.GetPixelID() == sitk.sitkUInt8
    assert same_geometry(image, output, tolerance=0)
    assert output.GetMetaData("fixture") == "three intensity bands"
    np.testing.assert_array_equal(sitk.GetArrayFromImage(output), expected)
    assert result.outputs["info"]["classes"] == [
        {"label": label, "count": int((expected == label).sum())} for label in (7, 8, 9)
    ]


def test_mask_fits_once_and_can_classify_excluded_voxels_without_refitting():
    values = np.array([[-8, 0, 0, 40], [-1000, -8, 40, 1400]], np.int16)
    selection = np.array([[6, 6, 6, 6], [0, 6, 6, 0]], np.int16)
    source = MedicalImage(sitk.GetImageFromArray(values))
    mask = MedicalImage(sitk.GetImageFromArray(selection))
    clock = TicketClock()
    packets = {
        "image": ValuePacket(source, {"ticket": clock.issue("source", "fixed", "mri")}),
        "mask": ValuePacket(mask, {"ticket": clock.issue("mask", "fixed", "roi-template")}),
    }
    strict = multi_otsu()
    assert strict.execute(packets) is None
    assert "different tickets" in strict.error
    clipped = multi_otsu(input_alignment="physical_grid").execute(packets)
    whole = multi_otsu(input_alignment="physical_grid", mask_output=False).execute(packets)
    cuts = clipped.outputs["thresholds"]
    assert len(cuts) == 2 and whole.outputs["thresholds"] == cuts
    expected = np.searchsorted(cuts, values, side="left") + 1
    np.testing.assert_array_equal(sitk.GetArrayFromImage(whole.outputs["image"].image), expected)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(clipped.outputs["image"].image), np.where(selection, expected, 0)
    )
    assert clipped.outputs["info"]["histogram_samples"] == 6
    assert whole.outputs["info"]["histogram_samples"] == 6
    assert whole.outputs["info"]["classified_samples"] == 8
    assert clipped.payloads["thresholds"]["ticket"]["value"] == "mri"


def test_equal_threshold_stays_in_lower_class_and_empty_classes_are_reported():
    values = np.full((4, 4), 14.0)
    source = MedicalImage(sitk.GetImageFromArray(values))
    mask = MedicalImage(sitk.GetImageFromArray(np.ones_like(values, dtype=np.uint8)))
    result = multi_otsu(mask_output=False).execute({"image": source, "mask": mask})
    assert result.outputs["thresholds"] == [14.0, 14.0]
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), 1)
    assert [row["count"] for row in result.outputs["info"]["classes"]] == [16, 0, 0]


@pytest.mark.parametrize(
    "settings, diagnostic",
    [
        ({"threshold_count": 2, "bins": 2}, "fewer thresholds"),
        ({"label_offset": 254}, "fit in UInt8"),
        ({"threshold_count": 8}, "work limit exceeded"),
        ({"return_bin_midpoint": "false"}, "checkbox"),
        ({"valley_emphasis": 1}, "checkbox"),
        ({"mask_output": None}, "checkbox"),
    ],
)
def test_impossible_parameters_fail_before_native_work(settings, diagnostic):
    block = multi_otsu(**settings)
    source = MedicalImage(sitk.Image(3, 4, sitk.sitkUInt8))
    assert block.execute({"image": source}) is None
    assert diagnostic in block.error
    assert not block.current_emissions


def test_mask_can_exclude_invalid_values_only_when_clipping_output():
    pixels = np.array([[np.nan, 1, 1], [2, 3, 3]], np.float32)
    inputs = {
        "image": MedicalImage(sitk.GetImageFromArray(pixels)),
        "mask": MedicalImage(sitk.GetImageFromArray(np.isfinite(pixels).astype(np.uint8))),
    }
    clipped = multi_otsu()
    result = clipped.execute(inputs)
    assert clipped.state == "pass", clipped.error
    assert sitk.GetArrayFromImage(result.outputs["image"].image)[0, 0] == 0
    whole = multi_otsu(mask_output=False)
    assert whole.execute(inputs) is None
    assert "finite samples" in whole.error


def test_saved_mri_compares_two_fits_and_colorizes_a_slice(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    copy = tmp_path / "multi-otsu.json"
    graph = Graph.load(root / "multi_otsu/hippocampus_001.json", registry)
    try:
        graph.save(copy)
    finally:
        graph.close()
    graph = Graph.load(copy, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.set_run_profile("balanced")
        graph.filmstrip_enabled = True
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        full, selected = (
            graph.blocks[name].last_result.outputs for name in ("global_fit", "selected_fit")
        )
        assert full["info"]["histogram_samples"] == 62_475
        assert selected["info"]["histogram_samples"] == 57_209
        assert full["thresholds"] == pytest.approx([43.745, 72.646], abs=0.001)
        assert selected["thresholds"] == pytest.approx([57.252, 81.098], abs=0.001)
        assert [row["count"] for row in selected["info"]["classes"]] == [22_275, 16_167, 18_767]
        labels = graph.blocks["slice"].last_result.outputs["image"]
        colors = graph.blocks["display"].last_result.outputs["image"]
        assert colors.shape == (*labels.shape, 3)
        assert np.unique(labels).tolist() == [0, 1, 2, 3]
        assert len(np.unique(colors.reshape(-1, 3), axis=0)) == 4
        paired = graph.blocks["comparison"].last_result.outputs["image"]
        whole = graph.blocks["global_display"].last_result.outputs["image"]
        np.testing.assert_array_equal(paired[:, :35], whole)
        np.testing.assert_array_equal(paired[:, 39:], colors)
        (row,) = graph.filmstrip.snapshot()
        assert row["ticket"]["value"] == "hippocampus_001" and row["override"].thumbnail
    finally:
        graph.close()
