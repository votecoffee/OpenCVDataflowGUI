"""Verify connected labels, native class handling, and calibrated previews."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, geometry

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("skimage.measure")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/volume_connected_components/volume_connected_components.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.label_volume", parameters=parameters)


def test_saved_example_distinguishes_face_edges_and_corners():
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        original = source.outputs["image"].image
        foreground = sitk.GetArrayFromImage(original) != 0
        pairs = (((3, 4), (3, 8)), ((3, 14), (7, 18)), ((3, 26), (7, 31)))
        for neighbors, count, joined in (
            (6, 5, (True, False, False)),
            (18, 4, (True, True, False)),
            (26, 3, (True, True, True)),
        ):
            result = graph.blocks[f"label_{neighbors}"].last_result
            volume = result.outputs["labels"].image
            labels = sitk.GetArrayFromImage(volume)
            assert labels.dtype == np.int32 and result.outputs["count"] == count
            np.testing.assert_array_equal(np.unique(labels), np.arange(count + 1))
            np.testing.assert_array_equal(labels != 0, foreground)
            assert result.outputs["info"]["foreground_voxels"] == 369
            assert geometry(volume) == geometry(original)
            assert volume.GetMetaData("fixture") == original.GetMetaData("fixture")
            assert result.payloads["labels"]["ticket"] == source.payloads["image"]["ticket"]
            color = graph.blocks[f"color_{neighbors}"].last_result.outputs
            np.testing.assert_array_equal(color["labels"], labels[4])
            for (a, b), same in zip(pairs, joined, strict=True):
                assert bool(labels[4][a] == labels[4][b]) == same
                assert np.array_equal(color["image"][a], color["image"][b]) == same
    finally:
        graph.close()


@pytest.mark.parametrize(
    "mode, expected",
    [("binary", [0, 1, 0, 2, 2, 2, 2, 0]), ("equal_values", [0, 1, 0, 2, 2, 3, 3, 0])],
)
def test_background_and_mask_are_applied_before_labeling(mode, expected):
    background = np.iinfo(np.uint32).max
    values = np.full((3, 3, 8), background, dtype=np.uint32)
    values[1, 1, 1:7] = [0, 0, background - 1, background - 1, 0, 0]
    roi = np.ones_like(values, dtype=np.uint8)
    roi[1, 1, 2] = 0
    image = sitk.GetImageFromArray(values)
    image.SetSpacing((0.4, 0.8, 1.6))
    mask = sitk.GetImageFromArray(roi)
    mask.CopyInformation(image)
    inputs = {"image": MedicalImage(image), "mask": MedicalImage(mask)}
    block = _block(input_mode=mode, connectivity=6, background_value=int(background))
    for _ in range(2):
        result = block.execute(inputs)
        assert result and result.passed, block.error
        output = sitk.GetArrayFromImage(result.outputs["labels"].image)
        np.testing.assert_array_equal(output[1, 1], expected)
        assert np.count_nonzero(output) == result.outputs["info"]["foreground_voxels"] == 5
        assert result.outputs["count"] == max(expected)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), values)

    mask.SetOrigin((0.0, 0.0, 1.0))
    assert block.execute(inputs) is None
    assert "must share the physical grid" in block.error


def test_component_ids_can_exceed_uint16():
    y, x = np.indices((512, 512))
    values = ((y + x) % 2).astype(np.uint8)[None, ...]
    block = _block(connectivity=6)
    result = block.execute({"image": MedicalImage(sitk.GetImageFromArray(values))})
    assert result and result.passed, block.error
    labels = sitk.GetArrayFromImage(result.outputs["labels"].image)
    assert labels.dtype == np.int32 and result.outputs["count"] == 131_072
    np.testing.assert_array_equal(labels[values != 0], np.arange(1, 131_073))


def test_empty_binary_volume_emits_zero_labels_and_count():
    block = _block()
    native = sitk.GetImageFromArray(np.zeros((3, 4, 5), np.float32))
    result = block.execute({"image": MedicalImage(native)})
    assert result and result.passed, block.error
    assert result.outputs["count"] == 0
    assert not sitk.GetArrayFromImage(result.outputs["labels"].image).any()


@pytest.mark.parametrize(
    "values, parameters, error",
    [
        (np.zeros((4, 5), np.uint8), {}, "scalar 3D"),
        (np.zeros((3, 4, 5), np.float32), {"input_mode": "equal_values"}, "integer volume"),
        (np.zeros((3, 4, 5), np.uint8), {"connectivity": 8}, "6, 18, 26"),
    ],
)
def test_invalid_volume_or_parameters_report_an_error(values, parameters, error):
    block = _block(**parameters)
    assert block.execute({"image": MedicalImage(sitk.GetImageFromArray(values))}) is None
    assert error in block.error
