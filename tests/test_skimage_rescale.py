"""Verify native intensity mappings, selection, storage and calibrated grids."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.payloads import ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, geometry
from opencv_dataflow.tickets import TicketClock

exposure = pytest.importorskip("skimage.exposure")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/intensity_rescaling/intensity_rescaling.json"
)


def _block(kind="skimage.rescale_intensity", **parameters):
    return builtin_registry().create(kind, parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_ramp_demonstrates_robust_percentiles_and_preserves_source_context(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        ramp = graph.blocks["ramp"].last_result
        extrema = graph.blocks["extrema"].last_result
        percentile = graph.blocks["percentile"].last_result
        full_image = extrema.outputs["image"]
        middle = percentile.outputs["image"]
        assert full_image.dtype == middle.dtype == np.uint8
        assert [full_image[1:-1].min(), full_image[1:-1].max()] == [39, 70]
        assert [middle[1:-1].min(), middle[1:-1].max()] == [0, 255]
        mapping = percentile.outputs["info"]["mappings"][0]
        assert mapping["input_range"] == [10_080, 17_840]
        assert mapping["output_range"] == [0, 255]
        assert mapping["below_input_range"] == mapping["above_input_range"] == 198
        assert percentile.payloads["image"]["spatial"] == ramp.payloads["image"]["spatial"]
        assert percentile.payloads["image"]["ticket"] == ramp.payloads["image"]["ticket"]
    finally:
        graph.close()


def test_signed_dtype_and_explicit_ranges_match_native_float_results():
    image = np.array([[-32768, -123], [10, 32767]], np.int16)
    block = _block(input_range="dtype", output_depth="float64")
    result = block.execute({"image": image})
    assert result and result.passed, block.error
    expected = exposure.rescale_intensity(
        image.astype(np.float64), in_range=(-32768, 32767), out_range=(-1, 1)
    )
    np.testing.assert_array_equal(result.outputs["image"], expected)
    block.parameters.update(
        input_range="explicit",
        input_low=-100,
        input_high=100,
        output_range="explicit",
        output_low=1.2,
        output_high=5.8,
    )
    result = block.execute({"image": image})
    assert result and result.passed, block.error
    expected = exposure.rescale_intensity(
        image.astype(np.float64), in_range=(-100, 100), out_range=(1.2, 5.8)
    )
    np.testing.assert_array_equal(result.outputs["image"], expected)


def test_masked_per_channel_mapping_preserves_channel_order_alpha_and_outside_intensity():
    pixels = np.array(
        [[[10, 1000, 100, 25700], [20, 1100, 130, 65535], [5, 30000, 220, 257]]], np.uint16
    )
    image = ImageArray(pixels, "bgra")
    mask = np.array([[255, 255, 0]], np.uint8)
    block = _block(channel_mode="per_channel", output_depth="uint8")
    expected = [[[0, 0, 0, 100], [255, 255, 255, 255], [5, 255, 220, 1]]]
    result = block.execute({"image": image, "mask": mask})
    assert result and result.passed, block.error
    output = result.outputs["image"]
    assert image_format(output) == "bgra" and output.dtype == np.uint8
    np.testing.assert_array_equal(output, expected)
    mappings = result.outputs["info"]["mappings"]
    assert [entry["channel"] for entry in mappings] == ["B", "G", "R"]
    assert [entry["input_range"] for entry in mappings] == [[10, 20], [1000, 1100], [100, 130]]
    assert result.outputs["info"]["outside_selection_clipped"] == 1
    block.parameters["outside_selection"] = "zero"
    result = block.execute({"image": image, "mask": mask})
    assert result and result.passed, block.error
    np.testing.assert_array_equal(result.outputs["image"][0, 2], [0, 0, 0, 1])


@pytest.mark.parametrize(("policy", "expected"), [("clip", 20), ("preserve", 77), ("midpoint", 10)])
def test_flat_range_policies_apply_when_percentiles_coincide(policy, expected):
    image = np.array([[1, 77, 77, 77, 250]], np.uint8)
    block = _block(
        input_range="percentile",
        lower_percentile=25,
        upper_percentile=75,
        output_range="explicit",
        output_low=0,
        output_high=20,
        flat_policy=policy,
    )
    result = block.execute({"image": image})
    assert result and result.passed, block.error
    np.testing.assert_array_equal(
        result.outputs["image"], image if policy == "preserve" else np.full_like(image, expected)
    )
    mapping = result.outputs["info"]["mappings"][0]
    assert mapping["flat"] and mapping["input_range"] == [77, 77]
    assert mapping["below_input_range"] == mapping["above_input_range"] == 1


def test_invalid_ranges_and_empty_mask_follow_block_error_contract():
    source = np.full((4, 5), 77, np.uint8)
    block = _block(flat_policy="error")
    assert block.execute({"image": source}) is None
    assert "range collapses" in block.error
    assert block.execute({"image": source, "mask": np.zeros_like(source)}) is None
    assert "Select at least one" in block.error
    block.parameters.update(input_range="explicit", input_low=10, input_high=-10)
    assert block.execute({"image": source}) is None
    assert "ordered intensity endpoints" in block.error
    block.parameters.update(input_range="percentile", lower_percentile=99, upper_percentile=2)
    assert block.execute({"image": source}) is None
    assert "Upper percentile" in block.error


def test_volume_rescaling_keeps_oblique_geometry_tags_and_ticket():
    sitk = pytest.importorskip("SimpleITK")
    values = np.arange(30, dtype=np.int16).reshape(2, 3, 5) - 20
    native = sitk.GetImageFromArray(values)
    native.SetOrigin((10, 20, 30))
    native.SetSpacing((0.5, 0.7, 1.2))
    native.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    native.SetMetaData("reference", "synthetic")
    selected = values <= -5
    mask = sitk.GetImageFromArray(selected.astype(np.uint8))
    ticket = TicketClock().issue("volume")
    payload = ValuePacket(MedicalImage(native), {"ticket": ticket})
    block = _block("skimage.rescale_intensity_volume", output_depth="float32")
    assert block.execute({"image": payload, "mask": MedicalImage(mask)}) is None
    assert "must share the physical grid" in block.error
    mask.CopyInformation(native)
    result = block.execute({"image": payload, "mask": MedicalImage(mask)})
    assert result and result.passed, block.error
    out = result.outputs["image"].image
    assert geometry(out) == geometry(native)
    assert out.GetMetaData("reference") == "synthetic"
    assert out.GetPixelID() == sitk.sitkFloat32
    assert result.payloads["image"]["ticket"] == ticket
    expected = values.astype(np.float32)
    expected[selected] = exposure.rescale_intensity(values[selected].astype(np.float64))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(out), expected)
