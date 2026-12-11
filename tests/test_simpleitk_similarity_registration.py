"""Verify uniform physical scaling in 2D and a saved 3D medical project."""

import math

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")


def test_similarity_2d_recovers_uniform_scale_and_rotation_on_anisotropic_grid():
    y, x = np.indices((54, 64))
    values = (
        66 * np.exp(-((x - 17) ** 2 + 1.5 * (y - 16) ** 2) / 53)
        + 42 * np.exp(-(1.4 * (x - 42) ** 2 + (y - 34) ** 2) / 38)
        + 29 * np.exp(-((x - 39) ** 2 + (y - 13) ** 2) / 22)
    ).astype(np.float32)
    fixed = sitk.GetImageFromArray(values)
    fixed.SetSpacing((1.25, 0.85))
    fixed.SetDirection((0, -1, 1, 0))
    fixed.SetOrigin((48, -18))
    center = (25.0, 20.0)
    known = sitk.Similarity2DTransform(1.09, math.radians(7), (2, -1), center)
    moving = sitk.Resample(fixed, fixed, known.GetInverse(), sitk.sitkLinear)

    parameters = {
        "center_xyz": list(center),
        "initialization": "explicit_offset",
        "initial_offset_xyz": [0.7, -0.3],
        "initial_rotation_degrees": [2],
        "initial_scale": 1.03,
    }
    block = builtin_registry().create("sitk.register_similarity", parameters=parameters)
    result = block.execute({"fixed": MedicalImage(fixed), "moving": MedicalImage(moving)})
    assert block.state == "pass", block.error
    outputs = result.outputs
    matrix = np.asarray(outputs["transform"])
    info = outputs["info"]
    initial = sitk.Similarity2DTransform(1.03, math.radians(2), (0.7, -0.3), center)
    np.testing.assert_allclose(info["initial_offset_xyz"], initial.TransformPoint((0, 0)))
    np.testing.assert_allclose(np.linalg.svd(matrix[:2, :2], compute_uv=False), [info["scale"]] * 2)
    np.testing.assert_allclose(matrix[:2, 2], outputs["offset_xyz"])
    assert info["scale"] == pytest.approx(1.09, abs=0.004)
    assert info["rotation_degrees"] == pytest.approx([7], abs=0.15)
    assert same_geometry(outputs["image"].image, fixed, tolerance=0)
    for index in ((17, 16), (42, 34), (39, 13)):
        point = fixed.TransformIndexToPhysicalPoint(index)
        np.testing.assert_allclose(
            (matrix @ [*point, 1])[:2], known.TransformPoint(point), atol=0.09
        )


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_similarity_requires_a_positive_initial_scale(scale):
    image = MedicalImage(sitk.GetImageFromArray(np.arange(42, dtype=np.float32).reshape(6, 7)))
    block = builtin_registry().create(
        "sitk.register_similarity", parameters={"initial_scale": scale}
    )
    assert block.execute({"fixed": image, "moving": image}) is None
    assert "Initial scale" in block.error
    assert not block.current_emissions
