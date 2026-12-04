"""Check native 3D morphology, footprint anchors, borders, and masked output."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import skimage_volume_morphology
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, geometry

sitk = pytest.importorskip("SimpleITK")
morphology = pytest.importorskip("skimage.morphology")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/volume_morphology/volume_morphology.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.morphology_volume", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_example_erodes_dilates_opens_and_closes_on_source_grid(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        native = source.outputs["image"].image
        original = sitk.GetArrayFromImage(native)
        assert (original[8, 3, 4], original[8, 12, 16]) == (850, 34)
        for name, dtype in (
            ("erosion", np.uint8),
            ("dilation", np.uint8),
            ("opening", np.uint16),
            ("closing", np.uint16),
        ):
            result = graph.blocks[name].last_result
            volume = result.outputs["image"].image
            values = sitk.GetArrayFromImage(volume)
            assert values.dtype == dtype
            assert geometry(volume) == geometry(native)
            assert volume.GetMetaData("fixture") == native.GetMetaData("fixture")
            assert result.payloads["image"]["ticket"] == source.payloads["image"]["ticket"]
            if name == "erosion":
                assert (
                    np.count_nonzero(values) == result.outputs["info"]["foreground_voxels"] == 125
                )
            elif name == "dilation":
                assert (
                    np.count_nonzero(values) == result.outputs["info"]["foreground_voxels"] == 644
                )
            elif name == "opening":
                assert values[8, 3, 4] == 0
            else:
                assert values[8, 12, 16] == 310
    finally:
        graph.close()


@pytest.mark.parametrize("operation", ["erosion", "dilation", "opening", "closing"])
@pytest.mark.parametrize("data_mode", ["grayscale", "binary"])
def test_matches_native_on_anisotropic_footprint_and_explicit_border(operation, data_mode):
    z, y, x = np.mgrid[:5, :6, :7]
    values = ((z**2 + 3 * y * x + 8 * x) % 80 - 40).astype(np.int16)
    native = sitk.GetImageFromArray(values)
    block = _block(
        operation=operation,
        input_mode=data_mode,
        footprint="box",
        radius_xyz=[2, 0, 1],
        mode="constant",
        cval=-11,
    )
    result = block.execute({"image": MedicalImage(native)})
    assert result and result.passed, block.error
    binary = data_mode == "binary"
    expected = getattr(morphology, operation)(
        values != 0 if binary else values,
        np.ones((3, 1, 5), bool),
        mode="constant",
        cval=1 if binary else -11,
    )
    if binary:
        expected = expected.astype(np.uint8) * 255
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), expected)
    assert result.outputs["info"]["output_depth"] == expected.dtype.name
    assert result.outputs["info"]["cval"] == (1 if binary else -11)


def test_custom_anchor_keeps_xyz_offset_and_output_mask_preserves_unselected_voxels():
    z, y, x = np.mgrid[:5, :6, :7]
    values = (100 * z + 10 * y + x).astype(np.uint16)
    native = sitk.GetImageFromArray(values)
    native.SetOrigin((10, 20, 30))
    custom = np.zeros((2, 3, 5), np.uint8)
    custom[0, 1, 1] = 1
    selected = np.zeros(values.shape, bool)
    selected[2, 3, 3] = True
    mask = sitk.GetImageFromArray(selected.astype(np.uint8))
    block = _block(
        operation="erosion",
        footprint="custom",
        custom_footprint=custom.tolist(),
        shift_xyz=[-1, 1, 0],
        mode="constant",
        cval=1000,
    )
    inputs = {"image": MedicalImage(native), "mask": MedicalImage(mask)}
    assert block.execute(inputs) is None
    assert "must share the physical grid" in block.error
    mask.CopyInformation(native)
    result = block.execute(inputs)
    assert result and result.passed, block.error
    expected = values.copy()
    expected[2, 3, 3] = values[1, 2, 3]
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), expected)
    assert result.outputs["info"]["anchor_xyz"] == [1, 2, 1]
    assert (
        result.outputs["info"]["selected_voxels"] == result.outputs["info"]["changed_voxels"] == 1
    )
    block.parameters["outside_selection"] = "zero"
    result = block.execute(inputs)
    assert result and result.passed, block.error
    expected[~selected] = 0
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), expected)


def test_constant_border_validation_and_work_limit(monkeypatch):
    native = MedicalImage(sitk.GetImageFromArray(np.ones((4, 5, 6), np.uint8)))
    block = _block(mode="constant", cval=-1)
    assert block.execute({"image": native}) is None
    assert "must fit uint8 storage" in block.error
    block.parameters.update(cval=0.5)
    assert block.execute({"image": native}) is None
    assert "must fit uint8 storage" in block.error
    block.parameters.update(mode="ignore")
    monkeypatch.setattr(skimage_volume_morphology, "_MAX_MORPHOLOGY_WORK", 1)
    assert block.execute({"image": native}) is None
    assert "morphology work limit" in block.error
