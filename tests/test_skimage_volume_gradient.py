"""Verify the 3D native edge filters and calibrated source-axis responses."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simpleitk_image import MedicalImage, geometry

sitk = pytest.importorskip("SimpleITK")
filters = pytest.importorskip("skimage.filters")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/volume_gradients/volume_gradients.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.gradient_volume", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_plane_reports_signed_physical_slopes_magnitude_and_source_frame(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        sobel = graph.blocks["sobel"].last_result
        find = (6, 8, [4, 14])
        slopes = [
            sitk.GetArrayFromImage(sobel.outputs[port].image)[find] for port in ("dx", "dy", "dz")
        ]
        np.testing.assert_allclose(slopes, [[0, 2], [-3, -3], [4, 4]], atol=1e-6)
        magnitude = sobel.outputs["response"].image
        np.testing.assert_allclose(
            sitk.GetArrayFromImage(magnitude)[find], np.sqrt([25 / 3, 29 / 3])
        )
        for method, expected, axes in (("scharr", [0, 2], ["x"]), ("prewitt", [-3, -3], ["y"])):
            result = graph.blocks[method].last_result
            native = result.outputs["response"].image
            np.testing.assert_allclose(sitk.GetArrayFromImage(native)[find], expected, atol=1e-6)
            assert result.outputs["info"]["computed_axes_xyz"] == axes
            assert geometry(native) == geometry(source.outputs["image"].image)
            assert native.GetMetaData("fixture") == "synthetic 3D stepped ramp"
            assert result.payloads["response"]["ticket"] == source.payloads["image"]["ticket"]
    finally:
        graph.close()


@pytest.mark.parametrize(
    ("method", "mode"), [("sobel", "constant"), ("scharr", "mirror"), ("prewitt", "wrap")]
)
def test_native_rms_and_signed_xyz_match_reference_kernels(method, mode):
    z, y, x = np.mgrid[:5, :6, :7]
    values = (x * y - z * y + 17 * z * x - 500).astype(np.int16)
    source = MedicalImage(sitk.GetImageFromArray(values))
    block = _block(method=method, mode=mode, cval=0.4, preserve_range=False)
    block.exposed_outputs += ["dx", "dy", "dz"]
    result = block.execute({"image": source})
    assert result and result.passed, block.error
    compare = getattr(filters, method)
    for port, axis in (("dx", 2), ("dy", 1), ("dz", 0)):
        expected = compare(values, axis=axis, mode=mode, cval=0.4)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs[port].image), expected)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(result.outputs["response"].image),
        compare(values, mode=mode, cval=0.4),
        atol=1e-14,
    )


def test_only_selected_and_exposed_axes_are_computed(monkeypatch):
    values = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    native_sobel = filters.sobel
    calls = []

    def tracked(*args, axis, **kwargs):
        calls.append(axis)
        return native_sobel(*args, axis=axis, **kwargs)

    monkeypatch.setattr(filters, "sobel", tracked)
    block = _block(response="x")
    block.exposed_outputs.append("dz")
    result = block.execute({"image": MedicalImage(sitk.GetImageFromArray(values))})
    assert result and result.passed, block.error
    assert calls == [2, 0]
    assert result.outputs["dx"] is result.outputs["dy"] is NO_VALUE
    assert result.outputs["info"]["computed_axes_xyz"] == ["x", "z"]
    expected = native_sobel(values, axis=2)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result.outputs["response"].image), expected
    )


def test_selection_can_clip_outputs_or_require_a_complete_native_neighborhood():
    z, y, x = np.mgrid[:5, :6, :7]
    values = (x**2 + y - z).astype(np.float64)
    native = sitk.GetImageFromArray(values)
    native.SetOrigin((11, 0, 0))
    valid = np.ones(values.shape, bool)
    valid[2, 2, 2] = False
    mask = sitk.GetImageFromArray(valid.astype(np.uint8))
    inputs = {"image": MedicalImage(native), "mask": MedicalImage(mask)}
    block = _block(method="scharr", response="x")
    assert block.execute(inputs) is None
    assert "must share the physical grid" in block.error
    mask.CopyInformation(native)
    result = block.execute(inputs)
    assert result and result.passed, block.error
    expected = np.where(valid, filters.scharr(values, axis=2), 0)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result.outputs["response"].image), expected
    )
    assert expected[2, 2, 1] != 0
    block.parameters["mask_mode"] = "valid_neighborhood"
    result = block.execute(inputs)
    assert result and result.passed, block.error
    expected = filters.scharr(values, axis=2, mask=valid)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result.outputs["response"].image), expected
    )
    assert expected[2, 2, 1] == 0


def test_euclidean_physical_magnitude_stays_finite_when_naive_squares_would_overflow():
    z, y, x = np.mgrid[:4, :4, :4]
    values = (z + y + x) * 1e200
    native = sitk.GetImageFromArray(values)
    native.SetSpacing((0.5, 1.0, 2.0))
    block = _block(derivative_units="physical", magnitude_norm="euclidean")
    result = block.execute({"image": MedicalImage(native)})
    assert result and result.passed, block.error
    output = sitk.GetArrayFromImage(result.outputs["response"].image)
    assert np.isfinite(output).all()
    assert output[1, 1, 1] == pytest.approx(np.sqrt(5.25) * 1e200)
    block.parameters["output_depth"] = "float32"
    assert block.execute({"image": MedicalImage(native)}) is None
    assert "exceed the working precision" in block.error
