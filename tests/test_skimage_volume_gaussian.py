"""Check calibrated volume smoothing, native boundary behavior and output masks."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import skimage_volume_gaussian
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")
filters = pytest.importorskip("skimage.filters")
util = pytest.importorskip("skimage.util")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/calibrated_volume_gaussian/calibrated_volume_gaussian.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.gaussian_volume", parameters=parameters)


def _physical_widths(image):
    values = sitk.GetArrayFromImage(image)
    weights = values / values.sum()
    result = []
    for axis, spacing in enumerate(reversed(image.GetSpacing())):
        marginal = weights.sum(axis=tuple(i for i in range(3) if i != axis))
        displacement = (np.arange(marginal.size) - marginal.size // 2) * spacing
        result.append(np.sqrt(np.dot(displacement**2, marginal)))
    return result[::-1]


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_impulse_distinguishes_physical_and_voxel_widths(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source_result = graph.blocks["source"].last_result
        source = source_result.outputs["image"].image
        widths = {"physical": [2, 2, 2], "voxels": [1, 2, 4]}
        for mode, expected in widths.items():
            result = graph.blocks[mode].last_result
            image = result.outputs["image"].image
            assert result.outputs["info"]["sigma_physical_xyz"] == expected
            assert geometry(image) == geometry(source)
            assert image.GetMetaData("fixture") == source.GetMetaData("fixture")
            assert result.payloads["image"]["ticket"] == source_result.payloads["image"]["ticket"]
            assert sitk.GetArrayViewFromImage(image).sum() == pytest.approx(60_000)
            np.testing.assert_allclose(_physical_widths(image), expected, atol=0.002)
        assert graph.blocks["physical"].last_result.outputs["info"]["sigma_voxels_xyz"] == [4, 2, 1]
    finally:
        graph.close()


@pytest.mark.parametrize("mode", ["constant", "mirror", "wrap"])
def test_anisotropic_axes_and_boundaries_match_native_gaussian(mode):
    values = np.arange(4 * 5 * 7, dtype=np.int16).reshape(4, 5, 7) - 30
    source = sitk.GetImageFromArray(values)
    source.SetSpacing((0.5, 1.5, 2.5))
    block = _block(
        sigma_axes=[0, 1.2, 2.5], mode=mode, cval=-90, truncate=2, output_depth="float32"
    )
    result = block.execute({"image": MedicalImage(source)})
    assert result and result.passed, block.error
    native = result.outputs["image"].image
    expected = filters.gaussian(
        values,
        sigma=(1, 1.2 / 1.5, 0),
        mode=mode,
        cval=-90,
        truncate=2,
        preserve_range=True,
        out=np.empty(values.shape, np.float32),
    )
    np.testing.assert_array_equal(sitk.GetArrayFromImage(native), expected)
    info = result.outputs["info"]
    assert info["output_depth"] == "float32"
    assert info["sigma_voxels_xyz"] == [0, 1.2 / 1.5, 1]
    assert info["radius_voxels_xyz"] == [0, 2, 2]


def test_normalized_mask_writes_only_selected_voxels_using_full_neighborhood():
    values = np.full((3, 5, 7), 2000, np.uint16)
    values[1, 2, 2] = 36000
    source = sitk.GetImageFromArray(values)
    source.SetOrigin((100, 0, 0))
    support = np.zeros(values.shape, np.uint8)
    support[1, 2, 3] = 255
    mask = sitk.GetImageFromArray(support)
    ticket = TicketClock().issue("masked sample")
    inputs = {
        "image": ValuePacket(MedicalImage(source), {"ticket": ticket}),
        "mask": MedicalImage(mask),
    }
    block = _block(preserve_range=False, sigma_units="voxels")
    assert block.execute(inputs) is None
    assert "share the physical grid" in block.error
    mask.CopyInformation(source)
    result = block.execute(inputs)
    assert result and result.passed, block.error
    normalized = util.img_as_float(values)
    expected = normalized.copy()
    expected[support != 0] = filters.gaussian(values, preserve_range=False)[support != 0]
    assert expected[1, 2, 3] > normalized[1, 2, 3]
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), expected)
    assert result.payloads["image"]["ticket"] == ticket
    assert result.outputs["info"]["selected_voxels"] == 1
    block.parameters["outside_selection"] = "zero"
    result = block.execute(inputs)
    assert result and result.passed, block.error
    expected[support == 0] = 0
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), expected)


def test_raw_source_storage_rounds_clips_and_normalized_integers_require_float():
    values = np.full((4, 5, 7), 65000, np.uint16)
    values[:, :, 3] = 58001
    source = MedicalImage(sitk.GetImageFromArray(values))
    block = _block(sigma_units="voxels", cval=84000, mode="constant", output_depth="source")
    result = block.execute({"image": source})
    assert result and result.passed, block.error
    native = filters.gaussian(values, mode="constant", cval=84000, preserve_range=True)
    expected = np.rint(np.clip(native, 0, 65535)).astype(np.uint16)
    stored = sitk.GetArrayFromImage(result.outputs["image"].image)
    assert stored.dtype == np.uint16
    np.testing.assert_array_equal(stored, expected)
    assert result.outputs["info"]["storage_clipped"] == np.count_nonzero(native > 65535) > 0
    block.parameters["preserve_range"] = False
    assert block.execute({"image": source}) is None
    assert "floating output" in block.error


def test_invalid_scales_and_work_are_rejected_before_filtering(monkeypatch):
    source = MedicalImage(sitk.GetImageFromArray(np.zeros((5, 4, 3), np.float32)))
    block = _block(sigma_axes=[1, 2])
    assert block.execute({"image": source}) is None
    assert "three sigma values" in block.error
    block.parameters.update(sigma_axes=[], sigma=1000)
    assert block.execute({"image": source}) is None
    assert "at most 512 voxels" in block.error
    block.parameters.update(sigma=100, truncate=9)
    assert block.execute({"image": source}) is None
    assert "kernel radius limit" in block.error
    block.parameters.update(sigma=2, truncate=4)
    monkeypatch.setattr(skimage_volume_gaussian, "_MAX_KERNEL_SAMPLES", 10)
    assert block.execute({"image": source}) is None
    assert "voxel-kernel work limit" in block.error
