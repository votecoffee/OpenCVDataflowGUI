"""Check image/volume Roberts parity, independent planes and output selection."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import skimage_roberts
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simpleitk_image import MedicalImage, geometry

sitk = pytest.importorskip("SimpleITK")
filters = pytest.importorskip("skimage.filters")
PROJECT = (
    Path(__file__).resolve().parents[1] / "examples/skimage tools/roberts_edges/roberts_edges.json"
)


def _block(kind="skimage.roberts", **parameters):
    return builtin_registry().create(kind, parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_example_replays_center_slice_parity_and_geometry(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        raw = source.outputs["image"].image
        assert graph.blocks["parity"].last_result.outputs["value"] == 0
        for key, expected_normal in (("xy", "z"), ("xz", "y")):
            result = graph.blocks[key].last_result
            native = result.outputs["response"].image
            assert geometry(native) == geometry(raw)
            assert native.GetMetaData("fixture") == "synthetic stepped signal"
            assert result.payloads["response"]["ticket"] == source.payloads["image"]["ticket"]
            assert result.outputs["info"]["normal_axis"] == expected_normal
        xz = graph.blocks["slice_xz"].last_result.outputs["image"]
        assert np.any(xz < 0) and np.any(xz > 0)
    finally:
        graph.close()


@pytest.mark.parametrize(
    ("plane", "axis", "response", "kernel"),
    [
        ("xy", 0, "magnitude", "roberts"),
        ("xz", 1, "negative_diagonal", "roberts_neg_diag"),
        ("yz", 2, "positive_diagonal", "roberts_pos_diag"),
    ],
)
def test_volume_planes_match_native_2d_calls(plane, axis, response, kernel):
    z, y, x = np.mgrid[:4, :6, :8]
    values = (10 * x - 3 * y**2 + 4 * z * y + 18 * z**2).astype(np.int16)
    native = sitk.GetImageFromArray(values)
    native.SetSpacing((0.4, 0.8, 1.6))
    block = _block("skimage.roberts_volume", plane=plane, response=response, preserve_range=False)
    result = block.execute({"image": MedicalImage(native)})
    assert result and result.passed, block.error
    output = sitk.GetArrayFromImage(result.outputs["response"].image)
    operation = getattr(filters, kernel)
    for index in range(values.shape[axis]):
        expected = operation(np.take(values, index, axis=axis))
        np.testing.assert_array_equal(np.take(output, index, axis=axis), expected)
    assert result.outputs["info"]["plane"] == plane
    assert result.outputs["info"]["slices"] == values.shape[axis]


def test_bgr_luminance_and_native_eroded_mask_match_image_kernel():
    y, x = np.mgrid[:7, :9]
    values = np.stack((13 * y, 2 * x, 8 * x + 6 * y, np.ones_like(x) * 9), axis=-1)
    pixels = ImageArray(values.astype(np.uint16), "bgra")
    selected = np.ones(x.shape, bool)
    selected[3, 4] = 0
    block = _block(response="positive_diagonal", mask_mode="valid_neighborhood")
    result = block.execute({"image": pixels, "mask": selected.astype(np.uint8)})
    assert result and result.passed, block.error
    output = result.outputs["response"]
    luminance = values[..., :3] @ np.array([0.114, 0.587, 0.299])
    np.testing.assert_allclose(
        output, filters.roberts_pos_diag(luminance, mask=selected), atol=1e-13
    )
    assert image_format(output) == "gray" and output.dtype == np.float64


def test_volume_mask_must_align_and_is_applied_in_the_chosen_slice_plane():
    values = np.arange(6 * 7 * 8, dtype=np.uint16).reshape(6, 7, 8)
    source = sitk.GetImageFromArray(values)
    source.SetOrigin((9, 4, 1))
    selected = np.ones(values.shape, np.uint8)
    selected[2, 3, 3] = 0
    mask = sitk.GetImageFromArray(selected)
    block = _block("skimage.roberts_volume", plane="xz", mask_mode="valid_neighborhood")
    inputs = {"image": MedicalImage(source), "mask": MedicalImage(mask)}
    assert block.execute(inputs) is None
    assert "must share the physical grid" in block.error
    mask.CopyInformation(source)
    result = block.execute(inputs)
    assert result and result.passed, block.error
    output = sitk.GetArrayFromImage(result.outputs["response"].image)
    expected = filters.roberts(values[:, 3, :].astype(np.float64), mask=selected[:, 3, :] != 0)
    np.testing.assert_array_equal(output[:, 3, :], expected)
    assert output[2, 3, 2] == 0
    assert output[2, 2, 2] > 0


def test_cancelled_volume_does_not_publish_partial_slices(monkeypatch):
    native = sitk.GetImageFromArray(np.zeros((5, 6, 8), dtype=np.uint16))
    block = _block("skimage.roberts_volume")
    called = 0

    def filter_then_stop(operation, values, selected, mask_mode):
        nonlocal called
        called += 1
        return np.zeros_like(values)

    monkeypatch.setattr(skimage_roberts, "_filter_plane", filter_then_stop)
    result = block.execute({"image": MedicalImage(native)}, cancelled=lambda: called > 0)
    assert result and not result.passed
    assert result.outputs["response"] is NO_VALUE
    assert result.outputs["info"] == {"status": "cancelled", "slices": 1}
