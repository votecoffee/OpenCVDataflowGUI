"""Check Lee topology across slices, mask selection, and calibrated output."""

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import label

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, geometry

sitk = pytest.importorskip("SimpleITK")
morphology = pytest.importorskip("skimage.morphology")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/volume_skeletonization/volume_skeletonization.json"
)


def test_saved_project_thins_a_connected_tube_across_slices():
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        original = source.outputs["image"].image
        result = graph.blocks["skeleton"].last_result
        output = result.outputs["mask"].image
        foreground = sitk.GetArrayFromImage(original) != 0
        skeleton = sitk.GetArrayFromImage(output)
        assert set(np.unique(skeleton)) == {0, 255}
        active = skeleton != 0
        assert np.count_nonzero(foreground) == 1050
        assert np.count_nonzero(active) == result.outputs["voxel_count"] == 39
        assert not np.any(active & ~foreground)
        assert label(active, structure=np.ones((3, 3, 3), bool))[1] == 1
        np.testing.assert_array_equal(np.flatnonzero(active.any(axis=(1, 2))), np.arange(3, 20))
        assert result.outputs["info"]["foreground_voxels"] == 1050
        assert geometry(output) == geometry(original)
        assert output.GetMetaData("fixture") == "synthetic branched tube"
        assert result.payloads["mask"]["ticket"] == source.payloads["image"]["ticket"]
        before = graph.blocks["before"].last_result.outputs["image"]
        after = graph.blocks["after"].last_result.outputs["image"]
        np.testing.assert_array_equal(before != 0, foreground[:, 10, :])
        np.testing.assert_array_equal(after, skeleton[:, 10, :])
    finally:
        graph.close()


def test_selection_is_applied_before_thinning():
    values = np.zeros((9, 9, 17), np.int16)
    values[1:8, 2:7, 1:16] = -17
    selection = np.zeros_like(values, np.uint8)
    selection[4:, :, :] = 255
    native = sitk.GetImageFromArray(values)
    native.SetSpacing((0.4, 0.8, 1.6))
    mask = sitk.GetImageFromArray(selection)
    mask.CopyInformation(native)
    block = builtin_registry().create("skimage.skeletonize_volume")
    result = block.execute({"image": MedicalImage(native), "mask": MedicalImage(mask)})
    assert result and result.passed, block.error
    foreground = values != 0
    expected = morphology.skeletonize(foreground & (selection != 0), method="lee")
    clipped = morphology.skeletonize(foreground, method="lee") & (selection != 0)
    assert expected.any() and np.any(expected != clipped)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result.outputs["mask"].image), expected.astype(np.uint8) * 255
    )
    assert result.outputs["info"]["selected_voxels"] == np.count_nonzero(selection)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(native), values)

    mask.SetOrigin((0.0, 0.0, 1.0))
    assert block.execute({"image": MedicalImage(native), "mask": MedicalImage(mask)}) is None
    assert "must share the physical grid" in block.error


def test_empty_volume_emits_a_zero_mask_and_count():
    block = builtin_registry().create("skimage.skeletonize_volume")
    volume = sitk.GetImageFromArray(np.zeros((3, 4, 5), np.uint8))
    result = block.execute({"image": MedicalImage(volume)})
    assert result and result.passed, block.error
    assert result.outputs["voxel_count"] == 0
    assert not sitk.GetArrayFromImage(result.outputs["mask"].image).any()


@pytest.mark.parametrize(
    "values, error",
    [
        (np.zeros((4, 5), np.uint8), "scalar 3D"),
        (np.full((3, 4, 5), np.nan, np.float32), "must be finite"),
        (np.zeros((129, 129, 129), np.uint8), "2,097,152"),
    ],
)
def test_rejects_invalid_or_oversized_volumes(values, error):
    block = builtin_registry().create("skimage.skeletonize_volume")
    assert block.execute({"image": MedicalImage(sitk.GetImageFromArray(values))}) is None
    assert error in block.error
