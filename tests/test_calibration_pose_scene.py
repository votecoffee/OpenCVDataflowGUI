"""Check calibrated camera and board transforms and their actual output geometry."""

import numpy as np
import pytest

from opencv_dataflow.calibration_pose_scene import CalibrationPoseScene

_PROFILE = {
    "model": "opencv_pinhole_v1",
    "camera_matrix": [[100.0, 0, 17.0], [0, 200.0, 21.0], [0, 0, 1.0]],
    "distortion": [0.0] * 5,
    "image_size": [81, 61],
    "rms_pixels": 0.12,
    "units": "mm",
    "views": 2,
}
_REPORT = {
    "model": "pinhole_fit_report_v1",
    "pose_direction": "board_to_camera",
    "translation_units": "mm",
    "rms_pixels": 0.12,
    "views": [
        {
            "view_index": 0,
            "image_name": "first.png",
            "rms_pixels": 0.1,
            "rotation_vector_radians": [0, 0, np.pi / 2],
            "translation_vector": [25, -35, 120],
        },
        {
            "view_index": 1,
            "image_name": "second.png",
            "rms_pixels": 0.13,
            "rotation_vector_radians": [0.1, -0.2, 0.05],
            "translation_vector": [41, 17, 130],
        },
    ],
}


def _result(block, profile=_PROFILE, report=_REPORT):
    return block.execute({"calibration": profile, "fit_report": report})


@pytest.mark.parametrize("reference", ("camera", "board"))
def test_reference_changes_the_pose_and_draws_the_corresponding_outlines(reference):
    tool = CalibrationPoseScene(
        parameters={
            "reference": reference,
            "board_width": 60,
            "board_height": 40,
            "frustum_depth": 20,
        }
    )
    result = _result(tool)
    assert result and result.passed, tool.error
    cloud, report = (result.outputs[name] for name in ("cloud", "report"))
    assert cloud.units == "mm"
    assert report["reference_frame"] == cloud.frame == f"calibration_{reference}"
    first, second = report["views"]
    assert first["image_name"] == "first.png" and second["image_name"] == "second.png"
    assert [v["view_number"] for v in report["views"]] == [1, 2]
    origin = np.array([25, -35, 120])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    frustum_corner = np.array([-3.4, -2.1, 20.0])
    points = cloud.points[(cloud.colors == first["color_rgb"]).all(axis=1)]
    pose = np.asarray(first["pose"])
    if reference == "board":
        np.testing.assert_allclose(pose[:3, 3], -rotation.T @ origin)
        np.testing.assert_allclose(pose[:3, :3], rotation.T, atol=1e-9)
        expected_corner = rotation.T @ (frustum_corner - origin)
        assert report["moving_geometry"] == "camera"
    else:
        np.testing.assert_allclose(pose[:3, 3], origin)
        np.testing.assert_allclose(pose[:3, :3], rotation, atol=1e-9)
        expected_corner = rotation @ [60, 40, 0] + origin
        assert report["moving_geometry"] == "board"
    assert np.linalg.norm(points - expected_corner, axis=1).min() < 1e-5


def test_selecting_one_view_preserves_its_color_and_view_number():
    full = _result(CalibrationPoseScene()).outputs
    selected = _result(CalibrationPoseScene(parameters={"view_number": 2})).outputs
    second = full["report"]["views"][1]
    assert selected["report"]["views"] == [second]
    first = full["report"]["views"][0]
    keep = (full["cloud"].colors != first["color_rgb"]).any(axis=1)
    np.testing.assert_array_equal(selected["cloud"].points, full["cloud"].points[keep])
    np.testing.assert_array_equal(selected["cloud"].colors, full["cloud"].colors[keep])


@pytest.mark.parametrize(
    ("profile", "report", "view", "error"),
    [
        ({**_PROFILE, "units": "m"}, _REPORT, 0, "same calibration"),
        (_PROFILE, {**_REPORT, "pose_direction": "camera_to_board"}, 0, "board-to-camera"),
        (_PROFILE, _REPORT, 3, "Choose a view"),
    ],
)
def test_rejects_inconsistent_input_contracts(profile, report, view, error):
    tool = CalibrationPoseScene(parameters={"view_number": view})
    assert _result(tool, profile, report) is None
    assert error in tool.error
