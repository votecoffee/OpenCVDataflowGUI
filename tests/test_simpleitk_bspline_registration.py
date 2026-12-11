"""Verify physical B-spline registration, field transport and label resampling."""

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")

def _planar_pair():
    y, x = np.indices((27, 37))
    pixels = (np.exp(-((x - 11) ** 2 + (y - 9) ** 2) / 12) * 58).astype(np.float32)
    fixed = sitk.GetImageFromArray(pixels)
    fixed.SetOrigin((3.0, 5.0))
    fixed.SetSpacing((0.8, 1.2))
    fixed.SetDirection((0.0, -1.0, 1.0, 0.0))
    moving = sitk.Image(fixed)
    moving.SetOrigin((5.4, 1.4))
    return MedicalImage(fixed), MedicalImage(moving)


def test_bspline_displacement_uses_physical_axes_and_rejects_a_stale_moving_grid():
    registry = builtin_registry()
    fixed, moving = _planar_pair()
    block = registry.create("sitk.register_bspline", parameters={"iterations": 15})
    result = block.execute({"fixed": fixed, "moving": moving})
    assert block.state == "pass", block.error
    field = result.outputs["displacement"]
    assert same_geometry(field.image, fixed.image, tolerance=0)
    vectors = sitk.GetArrayFromImage(field.image)
    assert vectors.shape == (27, 37, 2) and vectors.dtype == np.float64
    np.testing.assert_allclose(vectors, np.broadcast_to([2.4, -3.6], vectors.shape), atol=1e-6)
    assert result.outputs["info"]["initial_offset_xyz"] == pytest.approx([2.4, -3.6])
    assert result.outputs["info"]["coefficient_count"] == 50

    resample = registry.create("sitk.resample")
    packet = ValuePacket(field, result.payloads["displacement"])
    output = resample.execute({"image": moving, "reference": fixed, "displacement": packet})
    assert resample.state == "pass", resample.error
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(output.outputs["image"].image),
        sitk.GetArrayFromImage(fixed.image),
        atol=1e-5,
    )
    assert same_geometry(field.image, fixed.image, tolerance=0)

    assert resample.execute({"image": fixed, "reference": fixed, "displacement": packet}) is None
    assert "different moving grid" in resample.error
    assert not resample.current_emissions

    shifted = sitk.Image(field.image)
    shifted.SetOrigin((3.25, 5.0))
    assert (
        resample.execute(
            {"image": moving, "reference": fixed, "displacement": MedicalImage(shifted)}
        )
        is None
    )
    assert "exact reference grid" in resample.error


@pytest.mark.parametrize(
    ("mesh", "message"),
    [([2, 2, 2], "mesh dimension"), ([100, 100], "exceeds 4096"), ([0, 2], "positive integer")],
)
def test_bspline_rejects_invalid_meshes_before_native_execution(mesh, message):
    registry = builtin_registry()
    fixed, moving = _planar_pair()
    block = registry.create("sitk.register_bspline", parameters={"mesh_size_xyz": mesh})
    assert block.execute({"fixed": fixed, "moving": moving}) is None
    assert message in block.error
    assert not block.current_emissions
