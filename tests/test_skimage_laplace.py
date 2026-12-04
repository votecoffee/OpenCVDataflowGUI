"""Qualify the signed Laplace stencil, boundary modes and calibrated volume response."""

from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.simpleitk_image import MedicalImage, geometry

sitk = pytest.importorskip("SimpleITK")
filters = pytest.importorskip("skimage.filters")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/volume_laplacian/volume_laplacian.json"
)


def _block(kind="skimage.laplace", **parameters):
    return builtin_registry().create(kind, parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_volume_measures_signed_sample_and_physical_curvature(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        for units, expected, center in (("samples", 1, 6), ("physical", -8, 10.5)):
            laplace = graph.blocks[units].last_result
            output = laplace.outputs["response"].image
            values = sitk.GetArrayFromImage(output)
            np.testing.assert_array_equal(values[1:-1, 1:-1, 1:-1], expected)
            assert graph.blocks[f"stats_{units}"].last_result.outputs["value"] == expected
            assert output.GetMetaData("fixture") == "synthetic signed quadratic field"
            assert geometry(output) == geometry(source.outputs["image"].image)
            assert laplace.payloads["response"]["ticket"] == source.payloads["image"]["ticket"]
            assert laplace.outputs["info"]["center_coefficient"] == center
            assert laplace.outputs["info"]["nonzero_coefficients"] == 7
        assert graph.blocks["physical"].last_result.outputs["info"]["axis_weights_xyz"] == [
            4,
            1,
            0.25,
        ]
    finally:
        graph.close()


@pytest.mark.parametrize("ndim", [2, 3])
def test_native_default_stencil_matches_skimage_laplace_with_signed_normalization(ndim):
    shape = (7, 9) if ndim == 2 else (4, 7, 9)
    values = (np.arange(np.prod(shape)).reshape(shape) ** 2 % 1300 - 650).astype(np.int16)
    expected = filters.laplace(values)
    if ndim == 2:
        block, image = _block(preserve_range=False), values
    else:
        block = _block("skimage.laplace_volume", preserve_range=False)
        image = MedicalImage(sitk.GetImageFromArray(values))
    result = block.execute({"image": image})
    assert result and result.passed, block.error
    output = result.outputs["response"]
    actual = output if ndim == 2 else sitk.GetArrayFromImage(output.image)
    np.testing.assert_array_equal(actual, expected)
    assert result.outputs["info"]["nonzero_coefficients"] == 2 * ndim + 1


@pytest.mark.parametrize("sign", ["negative_laplacian", "laplacian"])
def test_constant_border_and_polarity_on_uniform_image(sign):
    values = np.full((4, 5), 2.0, np.float32)
    block = _block(sign=sign, mode="constant", cval=10, output_depth="float64")
    result = block.execute({"image": values})
    assert result and result.passed, block.error
    expected = np.zeros_like(values)
    expected[[0, -1], :] -= 8
    expected[:, [0, -1]] -= 8
    if sign == "laplacian":
        expected *= -1
    output = result.outputs["response"]
    assert output.dtype == np.float64
    np.testing.assert_array_equal(output, expected)


def test_color_luminance_and_eroded_mask_match_native_2d_filter():
    y, x = np.mgrid[:7, :8]
    pixels = np.stack((4 * y**2, x**2 + y, 2 * x**2, 0 * x + 5), axis=-1).astype(np.uint16)
    mask = np.ones(x.shape, bool)
    mask[3, 3] = False
    block = _block(mask_mode="valid_neighborhood")
    result = block.execute({"image": ImageArray(pixels, "bgra"), "mask": mask.astype(np.uint8)})
    assert result and result.passed, block.error
    luminance = pixels[..., :3] @ np.array([0.114, 0.587, 0.299])
    expected = filters.laplace(luminance, mask=mask)
    output = result.outputs["response"]
    assert image_format(output) == "gray"
    np.testing.assert_allclose(output, expected, atol=1e-12)
    assert output[3, 2] == 0
    assert output[3, 5] != 0


def test_physical_border_weights_and_sign_on_masked_volume():
    z, y, x = np.mgrid[:4, :5, :7]
    values = (x * y - x**2 + 2 * z**2 + y).astype(np.float64)
    source = sitk.GetImageFromArray(values)
    source.SetSpacing((0.5, 1.0, 3.0))
    support = np.ones(values.shape, np.uint8)
    support[1, 1, 1] = 0
    mask = sitk.GetImageFromArray(support)
    block = _block(
        "skimage.laplace_volume", sign="laplacian", mode="wrap", derivative_units="physical"
    )
    inputs = {"image": MedicalImage(source), "mask": MedicalImage(mask)}
    assert block.execute(inputs) is None
    assert "must share the physical grid" in block.error
    mask.CopyInformation(source)
    result = block.execute(inputs)
    assert result and result.passed, block.error
    expected = sum(
        ndimage.convolve1d(values, [1, -2, 1], axis=axis, mode="wrap") / spacing**2
        for axis, spacing in enumerate(reversed(source.GetSpacing()))
    )
    expected[support == 0] = 0
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(result.outputs["response"].image), expected, atol=1e-12
    )
    assert result.outputs["info"]["center_coefficient"] == pytest.approx(-2 * (4 + 1 + 1 / 9))
