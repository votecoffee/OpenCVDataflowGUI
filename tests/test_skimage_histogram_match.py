"""Check histogram matching with mixed formats, selections and physical grids."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage, geometry
from opencv_dataflow.tickets import TicketClock

exposure = pytest.importorskip("skimage.exposure")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples/skimage tools"


def _block(kind="skimage.match_histograms", **parameters):
    return builtin_registry().create(kind, parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_color_example_corrects_all_channels_and_keeps_source_frame(profile):
    path = EXAMPLES / "histogram_matching/histogram_matching.json"
    graph = Graph.load(path, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        reference = graph.blocks["reference"].last_result
        matched = graph.blocks["match"].last_result
        reference_image = reference.outputs["image"]
        image = matched.outputs["image"]
        assert image.dtype == reference_image.dtype == np.uint16
        assert image_format(image) == "bgr"
        assert not np.array_equal(source.outputs["image"], reference_image)
        np.testing.assert_array_equal(image, reference_image)
        assert graph.blocks["quality"].last_result.outputs["value"] == 0
        assert matched.outputs["info"]["clipped_values"] == 0
        assert matched.payloads["image"]["spatial"] == source.payloads["image"]["spatial"]
        assert matched.payloads["image"]["ticket"] == source.payloads["image"]["ticket"]
    finally:
        graph.close()


def test_mixed_depth_channels_are_matched_by_semantic_color_and_preserve_alpha():
    source = np.array([[[20, 180, 40, 12], [90, 60, 80, 240], [10, 90, 5, 36]]], np.uint8)
    reference = np.array(
        [[[1200, 65000, 20], [60000, 1000, 63000]], [[8000, 32000, 800], [49000, 40000, 3000]]],
        np.uint16,
    )
    block = _block(range_policy="dtype_scaled")
    result = block.execute(
        {"image": ImageArray(source, "bgra"), "reference": ImageArray(reference, "rgb")}
    )
    assert result and result.passed, block.error
    actual = result.outputs["image"]
    assert actual.dtype == np.uint8 and image_format(actual) == "bgra"
    expected = exposure.match_histograms(
        source[..., :3].astype(np.float64), reference[..., ::-1] / 257.0, channel_axis=-1
    )
    np.testing.assert_array_equal(actual[..., :3], np.rint(expected).astype(np.uint8))
    np.testing.assert_array_equal(actual[..., 3], source[..., 3])
    assert result.outputs["info"]["reference_samples"] == 4


def test_independent_selections_fit_raw_values_and_only_update_selected_pixels():
    source = np.array([[9, 21, 99], [45, 61, 255]], np.uint8)
    reference = np.array([[-5.5, 300.75, -900.1], [7.25, 80.5, 9000.1]])
    mask = np.array([[255, 255, 0], [255, 255, 0]], np.uint8)
    reference_mask = mask.copy()
    source_frame, ref_frame = frame([3, 2], "camera"), frame([3, 2], "atlas")
    ticket = TicketClock().issue("sample")
    block = _block(output_depth="float64")
    inputs = {
        "image": ValuePacket(source, {"spatial": source_frame, "ticket": ticket}),
        "reference": ValuePacket(reference, {"spatial": ref_frame}),
        "mask": ValuePacket(mask, {"spatial": source_frame}),
        "reference_mask": ValuePacket(reference_mask, {"spatial": ref_frame}),
    }
    result = block.execute(inputs)
    assert result and result.passed, block.error
    values = exposure.match_histograms(
        source[mask != 0].astype(np.float64), reference[reference_mask != 0]
    )
    expected = source.astype(np.float64)
    expected[mask != 0] = values
    np.testing.assert_array_equal(result.outputs["image"], expected)
    assert result.payloads["image"]["ticket"] == ticket
    assert (
        result.outputs["info"]["source_samples"] == result.outputs["info"]["reference_samples"] == 4
    )
    block.parameters["output_depth"] = "source"
    clipped = block.execute(inputs)
    assert clipped and clipped.passed, block.error
    assert clipped.outputs["info"]["clipped_values"] == 2
    expected[mask != 0] = np.rint(np.clip(values, 0, 255))
    np.testing.assert_array_equal(clipped.outputs["image"], expected.astype(np.uint8))


def test_luminance_matches_gray_reference_without_changing_color_differences():
    source = np.array([[[0.10, 0.20, 0.25], [0.20, 0.25, 0.30], [0.30, 0.40, 0.39]]])
    reference = np.array([[0.41, 0.5, 0.60], [0.63, 0.67, 0.72]])
    block = _block(channel_mode="luminance", output_depth="float64")
    result = block.execute({"image": ImageArray(source, "rgb"), "reference": reference})
    assert result and result.passed, block.error
    weights = np.array([0.299, 0.587, 0.114])
    expected_luma = exposure.match_histograms(source @ weights, reference)
    image = np.asarray(result.outputs["image"])
    np.testing.assert_allclose(image @ weights, expected_luma)
    np.testing.assert_allclose(np.diff(image, axis=2), np.diff(source, axis=2))


def test_scaled_float_source_output_clips_out_of_gamut_luminance_adjustment():
    source = ImageArray(np.array([[[1, 0, 0]]], np.float32), "rgb")
    reference = np.ones((1, 1), dtype=np.float32)
    block = _block(channel_mode="luminance", range_policy="dtype_scaled")
    result = block.execute({"image": source, "reference": reference})
    assert result and result.passed, block.error
    assert result.outputs["image"].dtype == np.float32
    np.testing.assert_allclose(result.outputs["image"], [[[1, 0.701, 0.701]]])
    assert result.outputs["info"]["clipped_values"] == 1


def test_histogram_match_reports_bad_channel_count_empty_scope_and_raw_range_requirements():
    block = _block()
    source = np.arange(8, dtype=np.float32).reshape(2, 4)
    assert block.execute({"image": source, "reference": np.ones((2, 4, 3), np.uint8)}) is None
    assert "requires two grayscale or two color" in block.error
    assert (
        block.execute(
            {"image": source, "reference": source, "mask": np.zeros(source.shape, np.uint8)}
        )
        is None
    )
    assert "Select at least one" in block.error
    block.parameters["range_policy"] = "dtype_scaled"
    assert block.execute({"image": source, "reference": source}) is None
    assert "float samples in [0, 1]" in block.error


def test_saved_volume_example_matches_distribution_on_calibrated_source_grid():
    sitk = pytest.importorskip("SimpleITK")
    path = EXAMPLES / "histogram_matching_volume/histogram_matching_volume.json"
    graph = Graph.load(path, builtin_registry())
    try:
        graph.set_run_profile("lean")
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        reference = graph.blocks["reference"].last_result.outputs["image"].image
        result = graph.blocks["match"].last_result
        source_image = source.outputs["image"].image
        output = result.outputs["image"].image
        assert reference.GetSize() != source_image.GetSize()
        assert geometry(output) == geometry(source_image)
        assert output.GetMetaData("fixture") == source_image.GetMetaData("fixture")
        assert result.payloads["image"]["ticket"] == source.payloads["image"]["ticket"]
        assert output.GetPixelID() == source_image.GetPixelID() == sitk.sitkInt16
        actual = sitk.GetArrayFromImage(output)
        expected = sitk.GetArrayFromImage(reference).transpose(2, 1, 0)
        np.testing.assert_array_equal(actual, expected)
    finally:
        graph.close()


def test_volume_masks_are_validated_on_their_own_grid_and_leave_other_voxels_unchanged():
    sitk = pytest.importorskip("SimpleITK")
    source = np.arange(-12, 0, dtype=np.int16).reshape(2, 2, 3)
    target = (np.arange(8, dtype=np.float64) * 30 - 120).reshape(2, 2, 2)
    source_mask, target_mask = (source % 2 == 0), (target > -100)
    native = sitk.GetImageFromArray(source)
    native.SetSpacing((0.4, 0.7, 1.8))
    reference = sitk.GetImageFromArray(target)
    reference.SetOrigin((8, 5, 3))
    source_mask_image = sitk.GetImageFromArray(source_mask.astype(np.uint8))
    ref_mask_image = sitk.GetImageFromArray(target_mask.astype(np.uint8))
    ref_mask_image.CopyInformation(reference)
    block = _block("skimage.match_histograms_volume", output_depth="float64")
    inputs = {
        "image": MedicalImage(native),
        "reference": MedicalImage(reference),
        "mask": MedicalImage(source_mask_image),
        "reference_mask": MedicalImage(ref_mask_image),
    }
    assert block.execute(inputs) is None
    assert "must share the physical grid" in block.error
    source_mask_image.CopyInformation(native)
    result = block.execute(inputs)
    assert result and result.passed, block.error
    expected = source.astype(np.float64)
    expected[source_mask] = exposure.match_histograms(expected[source_mask], target[target_mask])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), expected)
