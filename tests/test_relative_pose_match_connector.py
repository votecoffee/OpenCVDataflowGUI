"""Verify the relative-pose match connector and its downstream fit mask."""

import cv2
import numpy as np
import pytest

from opencv_dataflow.geometry3d_common import camera_record
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.relative_pose import IndependentRelativePose

TRANSLATION = np.array([-0.2, 0.012, 0.016])


@pytest.fixture
def observations():
    rng = np.random.default_rng(74)
    xyz = rng.uniform([-0.6, -0.5, 1.5], [0.6, 0.5, 3.4], size=(64, 3))
    k_left = np.array([[530.0, 0, 320], [0, 530.0, 240], [0, 0, 1]])
    k_right = np.array([[460.0, 0, 383], [0, 470.0, 247], [0, 0, 1]])
    d_left = np.array([-0.08, 0.025, 0.0001, 0.00015, 0])
    d_right = np.array([-0.04, 0.006, 0.001, 0])
    left, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k_left, d_left)
    right, _ = cv2.fisheye.projectPoints(
        xyz[:, None, :], np.array([0.017, 0.065, 0.01]), TRANSLATION, k_right, d_right
    )
    left_size, right_size = [640, 480], [752, 500]
    pair = {
        "query_points": left.reshape(-1, 2).tolist(),
        "train_points": right.reshape(-1, 2).tolist(),
        "query_size": left_size,
        "train_size": right_size,
    }
    cameras = {
        "camera_left": camera_record(k_left, d_left, left_size, frame="left"),
        "camera_right": camera_record(k_right, d_right, right_size, frame="right", lens="fisheye"),
    }
    return cameras, pair, xyz


def test_match_record_and_point_ports_agree(observations):
    cameras, pair, xyz = observations
    relative = IndependentRelativePose(
        parameters={"baseline_length": float(np.linalg.norm(TRANSLATION))}
    )
    from_matches = relative.execute({**cameras, "matches": pair})
    from_points = relative.execute(
        {**cameras, "points_left": pair["query_points"], "points_right": pair["train_points"]}
    )
    assert from_matches.passed and from_points.passed
    assert (
        from_matches.outputs["fit"]
        == from_points.outputs["fit"]
        == {
            "source_image_size": [640, 480],
            "target_image_size": [752, 500],
            "inlier_mask": [True] * len(xyz),
        }
    )
    np.testing.assert_allclose(from_matches.outputs["cloud"].points, xyz, atol=3e-5)
    relative.exposed_outputs.remove("fit")
    hidden_fit = relative.execute({**cameras, "matches": pair})
    assert hidden_fit.passed and hidden_fit.outputs["fit"] is NO_VALUE
    np.testing.assert_array_equal(
        from_matches.outputs["cloud"].attributes["source_index"], np.arange(len(xyz))
    )


def test_match_input_rejects_ambiguous_sources_and_wrong_grids(observations):
    cameras, pair, _ = observations
    relative = IndependentRelativePose()
    conflicting = {**cameras, "matches": pair, "points_left": pair["query_points"]}
    assert relative.execute(conflicting) is None
    assert "Connect a match record or both point lists" in relative.error
    wrong_grid = {**pair, "train_size": [800, 480]}
    assert relative.execute({**cameras, "matches": wrong_grid}) is None
    assert "Train image size differs" in relative.error


def test_empty_match_record_emits_diagnosis_without_pose(observations):
    cameras, pair, _ = observations
    relative = IndependentRelativePose()
    empty = {**pair, "query_points": [], "train_points": []}
    result = relative.execute({**cameras, "matches": empty})
    assert result and not result.passed
    assert result.outputs["pose"] is NO_VALUE and result.outputs["fit"]["inlier_mask"] == []
    assert result.outputs["report"]["status"] == "insufficient_pairs"
