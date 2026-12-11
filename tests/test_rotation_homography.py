"""Check known ray projection and reject invalid rotation-only geometry."""
import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.geometry3d_common import camera_record, pose_matrix, pose_record


def cameras():
    return (
        camera_record([[470, 0, 270], [0, 460, 190], [0, 0, 1]], [0] * 5, [540, 380], frame="source"),
        camera_record([[660, 0, 318], [0, 670, 242], [0, 0, 1]], [], [640, 480], frame="target"),
    )


def inputs_for(angle=15, shift=(0, 0, 0), source_frame="source"):
    source, target = cameras()
    rotation = cv2.Rodrigues(np.float64([0, np.deg2rad(angle), 0]))[0]
    pose = pose_record(pose_matrix(rotation, shift), source_frame, "target")
    return {"source_camera": source, "target_camera": target, "source_to_target": pose}


def test_rotation_homography_maps_pixels_as_independent_camera_ray_projection():
    block = builtin_registry().create("3d.rotation_homography")
    inputs = inputs_for()
    result = block.execute(inputs)
    assert result is not None, block.error
    transform = result.outputs["transform"]
    assert transform["source_image_size"] == [540, 380]
    assert transform["target_image_size"] == [640, 480]

    pixels = np.float64([[0, 0], [110, 85], [240, 125], [539, 379], [300, 200]])
    source, target = (np.float64(v["camera_matrix"]) for v in cameras())
    normalized = cv2.undistortPoints(pixels[:, None], source, None).reshape(-1, 2)
    rays = np.c_[normalized, np.ones(len(normalized))]
    expected = cv2.projectPoints(
        rays, np.float64([0, np.deg2rad(15), 0]), np.zeros(3), target, None
    )[0]
    actual = cv2.perspectiveTransform(pixels[:, None], np.float64(transform["source_to_target"]))
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"source_frame": "other"}, "source camera frame to the target"),
        ({"shift": (0.003, 0, 0)}, "shared optical center"),
        ({"angle": 85}, "target camera horizon"),
    ],
)
def test_rotation_homography_guards_frame_translation_and_horizon(settings, message):
    block = builtin_registry().create("3d.rotation_homography")
    assert block.execute(inputs_for(**settings)) is None
    assert message in block.error and block.error_kind == "invalid"


def test_rotation_homography_rejects_distortion_and_reuses_valid_intrinsics():
    block = builtin_registry().create("3d.rotation_homography")
    inputs = inputs_for(angle=0)
    inputs["source_camera"]["distortion"][0] = 0.01
    assert block.execute(inputs) is None
    assert "rectified camera model" in block.error
    inputs["source_camera"]["distortion"][0] = 0
    result = block.execute(inputs)
    assert result is not None, block.error
    source = np.float64(inputs["source_camera"]["camera_matrix"])
    target = np.float64(inputs["target_camera"]["camera_matrix"])
    np.testing.assert_allclose(result.outputs["transform"]["source_to_target"], target @ np.linalg.inv(source))
