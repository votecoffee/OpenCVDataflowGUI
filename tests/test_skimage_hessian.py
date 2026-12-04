"""Native determinant parity, signed curvature, and calibrated volume units."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage
from opencv_dataflow.tickets import TicketClock

feature = pytest.importorskip("skimage.feature")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/hessian_determinant/hessian_determinant.json"
)


def tool(kind="hessian_matrix_det", **parameters):
    return builtin_registry().create(f"skimage.{kind}", parameters=parameters)


@pytest.mark.parametrize("method", ["exact", "approximate"])
def test_native_parity_with_mask_and_image_frame(method):
    pixels = np.random.default_rng(59).integers(1000, 50000, (45, 60), dtype=np.uint16)
    mask = np.zeros(pixels.shape, dtype=np.uint8)
    mask[5:39, 8:53] = 255
    spatial = frame([60, 45], "panel")
    ticket = TicketClock().issue("fixture")
    options = {"sigma": 3.5} if method == "approximate" else {"sigma_axes": [1.3, 2.1]}
    block = tool(method=method, **options)
    actual = block.execute(
        {"image": ValuePacket(pixels, {"ticket": ticket, "spatial": spatial}), "mask": mask}
    )
    assert actual is not None, block.error
    expected = feature.hessian_matrix_det(
        pixels,
        sigma=3.5 if method == "approximate" else (2.1, 1.3),
        approximate=method == "approximate",
    )
    np.testing.assert_allclose(actual.outputs["response"], np.where(mask, expected, 0), atol=1e-15)
    assert actual.outputs["response"].dtype == np.float64
    assert actual.payloads["response"]["spatial"] == spatial
    assert actual.payloads["response"]["ticket"] == ticket
    assert np.all(actual.graphics["Signed determinant"][mask == 0] == 128)


def test_approximate_scale_limits_are_contained():
    pixels = np.zeros((12, 13), dtype=np.uint8)
    block = tool(method="approximate", sigma=2)
    assert block.execute({"image": pixels}) is None
    assert "sigma of at least 3" in block.error
    block.parameters.update(sigma=4, sigma_axes=[3, 4])
    assert block.execute({"image": pixels}) is None
    assert "scalar sigma" in block.error


def test_volume_exact_respects_physical_units_and_grid():
    sitk = pytest.importorskip("SimpleITK")
    z, y, x = np.mgrid[-14:15, -15:16, -19:20]
    volume_data = 1000.0 + 2 * x**2 + 3 * y**2 - 5 * z**2
    native = sitk.GetImageFromArray(volume_data)
    native.SetOrigin((10, 20, 30))
    native.SetSpacing((0.4, 0.8, 1.6))
    native.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    selected = (abs(x) < 7) & (abs(y) < 7) & (abs(z) < 7)
    mask = sitk.GetImageFromArray(selected.astype(np.uint8))
    mask.CopyInformation(native)
    block = tool(
        "hessian_matrix_det_volume",
        sigma=1.2,
        sigma_units="physical",
        derivative_units="physical",
    )
    inputs = {"image": MedicalImage(native), "mask": MedicalImage(mask)}
    result = block.execute(inputs)
    assert result is not None, block.error
    output = result.outputs["response"].image
    assert output.GetOrigin() == native.GetOrigin()
    assert output.GetSpacing() == native.GetSpacing()
    assert output.GetDirection() == native.GetDirection()
    divisor = np.prod(native.GetSpacing()) ** 2
    expected = feature.hessian_matrix_det(volume_data, sigma=(0.75, 1.5, 3.0), approximate=False)
    actual = sitk.GetArrayFromImage(output)
    np.testing.assert_allclose(actual, np.where(selected, expected / divisor, 0))
    np.testing.assert_allclose(result.outputs["info"]["sigma_voxels_xyz"], [3, 1.5, 0.75])
    assert actual[14, 15, 19] == pytest.approx(-240 / divisor)
    mask.SetOrigin((0, 0, 0))
    assert block.execute({"image": inputs["image"], "mask": MedicalImage(mask)}) is None
    assert "share the physical image grid" in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_signed_curvature_example(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks()), [
            (block.id, block.error) for block in graph.processing_blocks()
        ]
        exact = graph.blocks["exact"].last_result.outputs["response"]
        approximate = graph.blocks["approximate"].last_result.outputs["response"]
        expected = 96 / 65535**2
        assert exact[60, 55] == pytest.approx(expected, rel=1e-10)
        assert exact[60, 165] == pytest.approx(-expected, rel=1e-10)
        assert approximate[60, 55] > 0 and approximate[60, 165] < 0
        assert exact[0, 0] == approximate[0, 0] == 0
    finally:
        graph.close()
