"""Qualify Demons filter selection and fixed-to-moving displacement replay."""

import numpy as np
import pytest

from opencv_dataflow.payloads import ValuePacket, metadata
from opencv_dataflow.simpleitk_demons import ApplyMedicalDisplacement, MedicalDemonsRegistration
from opencv_dataflow.simpleitk_image import MedicalImage, geometry, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def pair():
    y, x = np.ogrid[:20, :24]
    texture = (86 * np.exp(-((x - 9) ** 2 + (y - 8) ** 2) / 30)
               + 33 * np.exp(-((x - 17) ** 2 + (y - 14) ** 2) / 10))
    fixed = sitk.GetImageFromArray(texture.astype(np.float32))
    fixed.SetOrigin((6.0, -4.0))
    fixed.SetSpacing((0.8, 1.2))
    fixed.SetDirection((0.0, -1.0, 1.0, 0.0))
    moving = sitk.Resample(
        fixed, fixed, sitk.TranslationTransform(2, (0, -0.8)), sitk.sitkLinear
    )
    return fixed, moving


@pytest.mark.parametrize(("method", "native_name"), (
    ("classic", "Demons"),
    ("fast_symmetric", "FastSymmetricForcesDemons"),
    ("symmetric", "SymmetricForcesDemons"),
    ("diffeomorphic", "DiffeomorphicDemons"),
))
def test_single_scale_matches_the_selected_native_filter(method, native_name):
    fixed, moving = pair()
    ticket = TicketClock().issue("test")
    block = MedicalDemonsRegistration(parameters={
        "method": method, "shrink_factors": [1], "smoothing_sigmas": [0.0],
        "iterations": 8, "work_units": 1, "maximum_rms_error": 0.0,
    })
    result = block.execute({
        "fixed": ValuePacket(MedicalImage(fixed), {"ticket": ticket}),
        "moving": MedicalImage(moving),
    })
    assert result is not None, block.error
    field = result.outputs["displacement"]
    solver = getattr(sitk, native_name + "RegistrationFilter")()
    solver.SetNumberOfIterations(8)
    solver.SetNumberOfWorkUnits(1)
    solver.SetMaximumRMSError(0.0)
    solver.SetStandardDeviations(1.0)
    expected = solver.Execute(fixed, moving)
    np.testing.assert_allclose(
        sitk.GetArrayViewFromImage(field.image), sitk.GetArrayViewFromImage(expected), atol=1e-10
    )
    assert same_geometry(field.image, fixed, tolerance=0)
    assert metadata(field)["medical_displacement"]["moving_grid"] == geometry(moving)
    assert metadata(result.outputs["review"])["ticket"] == ticket
    assert result.outputs["review"].shape == (20, 24, 3)


def test_displacement_replay_preserves_labels_and_rejects_an_unmatched_moving_grid():
    fixed, moving = pair()
    fitting = MedicalDemonsRegistration(parameters={"iterations": 5, "work_units": 1})
    result = fitting.execute({"fixed": MedicalImage(fixed), "moving": MedicalImage(moving)})
    field = result.outputs["displacement"]
    labels = sitk.Cast(moving > 25, sitk.sitkUInt16) * 1043
    replay = ApplyMedicalDisplacement()
    resampled = replay.execute({"image": MedicalImage(labels), "displacement": field})
    assert resampled is not None, replay.error
    actual = resampled.outputs["image"].image
    expected = sitk.Resample(
        labels, fixed, sitk.DisplacementFieldTransform(sitk.Image(field.image)),
        sitk.sitkNearestNeighbor,
    )
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(actual),
                                  sitk.GetArrayViewFromImage(expected))
    assert actual.GetPixelID() == sitk.sitkUInt16
    assert "medical_displacement" not in metadata(resampled.outputs["image"])

    wrong_grid = sitk.Image(labels)
    wrong_grid.SetOrigin((2.0, 3.0))
    assert replay.execute({"image": MedicalImage(wrong_grid), "displacement": field}) is None
    assert "supplied moving image grid" in replay.error


def test_demons_rejects_an_invalid_schedule_and_can_stop_before_output():
    fixed, moving = pair()
    inputs = {"fixed": MedicalImage(fixed), "moving": MedicalImage(moving)}
    block = MedicalDemonsRegistration(parameters={"shrink_factors": [4, 2]})
    assert block.execute(inputs) is None
    assert "ending at 1" in block.error
    assert block.error_kind == "invalid"
    block.parameters["shrink_factors"] = [2, 1]
    assert block.execute(inputs, cancelled=lambda: True) is None
    assert "registration stopped" in block.error
