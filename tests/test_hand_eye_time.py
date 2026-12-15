"""Timing calibration with deliberately shifted acquisition stamps."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from opencv_dataflow.geometry3d_common import pose_matrix, pose_record
from opencv_dataflow.hand_eye_time import HandEyeTimeCalibration
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.payloads import NO_VALUE


def marker_motion(time):
    ax = 0.40 * np.sin(1.18 * time) + 0.16 * np.cos(2.9 * time)
    ay = 0.36 * np.cos(1.47 * time) + 0.10 * np.sin(3.8 * time)
    az = 0.53 * np.sin(0.72 * time + 0.3)
    position = [
        0.48 + 0.12 * np.cos(1.55 * time),
        0.09 * np.sin(2.9 * time),
        0.36 + 0.08 * np.sin(2.1 * time),
    ]
    return pose_matrix(Rotation.from_euler("xyz", [ax, ay, az]).as_matrix(), position)


def fixture(arrangement, offset_ms):
    epoch = 1_790_000_000_000_000_000
    run = "moving-board" if arrangement == "fixed_camera" else "moving-camera"
    mount = pose_matrix(
        Rotation.from_euler("xyz", [0.13, -0.20, 0.09]).as_matrix(), [0.04, -0.02, 0.07]
    )
    station = pose_matrix(
        Rotation.from_euler("xyz", [0.25, 0.05, -0.10]).as_matrix(), [0.31, 0.03, -0.65]
    )
    moving_camera = arrangement == "robot_mounted_camera"
    mount_frame, station_frame = (
        ("camera_optical_frame", "charuco_board")
        if moving_camera
        else ("charuco_board", "camera_optical_frame")
    )
    data = dict(
        schema="hand_eye_motion_v1",
        run_id=run,
        clock_domain="simulated_clock",
        robot_track=[],
        observations=[],
    )
    for stamp in range(0, 3_000_000_001, 10_000_000):
        data["robot_track"].append(
            dict(
                stamp_ns=epoch + stamp,
                run_id=run,
                pose=pose_record(marker_motion(stamp / 1e9), "tool0", "base_link", "m"),
            )
        )
    for index, stamp in enumerate(range(275_000_000, 2_755_000_000, 95_000_000)):
        robot = marker_motion(stamp / 1e9)
        target_camera = np.linalg.inv(station) @ robot @ mount
        if moving_camera:
            target_camera = np.linalg.inv(target_camera)
        data["observations"].append(
            dict(
                stamp_ns=epoch + stamp - round(offset_ms * 1e6),
                run_id=run,
                id=f"view_{index:02d}",
                role="held_out" if index % 5 == 4 else "train",
                pose=pose_record(target_camera, "charuco_board", "camera_optical_frame", "m"),
            )
        )
    return data, mount, station, mount_frame, station_frame


@pytest.mark.parametrize(
    ("arrangement", "expected"),
    [("fixed_camera", 31.7), ("robot_mounted_camera", -25.2), ("fixed_camera", 0.0)],
)
def test_recovers_fractional_offset_with_correct_sign_and_frame_direction(arrangement, expected):
    data, mount, station, mount_frame, station_frame = fixture(arrangement, expected)
    result = HandEyeTimeCalibration(parameters={"arrangement": arrangement}).process(
        {"motion": data}
    )
    assert result.passed
    assert abs(result.outputs["offset_ms"] - expected) < 0.3
    assert result.outputs["correction"] == {
        "model": "pose_time_correction_v1",
        "clock": data["clock_domain"],
        "run_id": data["run_id"],
        "offset_ms": result.outputs["offset_ms"],
    }
    assert result.outputs["mount_to_gripper"]["source_frame"] == mount_frame
    assert result.outputs["station_to_base"]["source_frame"] == station_frame
    np.testing.assert_allclose(
        result.outputs["mount_to_gripper"]["source_to_target"], mount, atol=0.001
    )
    np.testing.assert_allclose(
        result.outputs["station_to_base"]["source_to_target"], station, atol=0.001
    )
    report = result.outputs["report"]
    assert report["status"] == "accepted"
    assert (
        report["held_out_views_used_in_fit"] == 0 and report["heldout"]["translation_rms_mm"] < 0.1
    )
    assert result.graphics["Timing search"].shape == (300, 640, 3)


def test_rejects_bad_heldout_without_changing_training_fit():
    data, *_ = fixture("fixed_camera", 31.7)
    block = HandEyeTimeCalibration()
    before = block.process({"motion": data})
    for row in data["observations"]:
        if row["role"] == "held_out":
            row["pose"]["source_to_target"][0][3] += 0.03
    after = block.process({"motion": data})
    assert not after.passed and after.outputs["offset_ms"] is NO_VALUE
    assert after.outputs["correction"] is NO_VALUE
    assert after.outputs["station_to_base"] is NO_VALUE
    assert after.outputs["report"]["status"] == "closure_rejected"
    assert before.outputs["report"]["offset_ms"] == after.outputs["report"]["offset_ms"]
    assert before.outputs["report"]["fit"] == after.outputs["report"]["fit"]


@pytest.mark.parametrize(
    "problem",
    [
        "gap",
        "rewind",
        "extrapolation",
        "mixed_generation",
        "repeat_id",
    ],
)
def test_rejects_invalid_observation_timeline(problem):
    data, *_ = fixture("fixed_camera", 31.7)
    if problem == "gap":
        del data["robot_track"][22:36]
    elif problem == "rewind":
        data["robot_track"][21]["stamp_ns"] -= 20_000_000
    elif problem == "extrapolation":
        del data["robot_track"][:27]
    elif problem == "mixed_generation":
        data["observations"][4]["run_id"] = "before_reset"
    elif problem == "repeat_id":
        data["observations"][4]["id"] = data["observations"][0]["id"]
    with pytest.raises(ValidationError):
        HandEyeTimeCalibration().process({"motion": data})


@pytest.mark.parametrize(
    ("parameters", "constant_pose", "reason"),
    [
        ({"min_offset_ms": -20.0, "max_offset_ms": 20.0}, False, "hand_eye_timing_search_boundary"),
        ({"min_profile_separation_mm": 100.0}, False, "hand_eye_timing_search_ambiguous"),
        ({}, True, "hand_eye_timing_spatial_fit_unavailable"),
    ],
)
def test_rejected_search_retains_diagnostics_but_has_no_calibration(
    parameters, constant_pose, reason
):
    data, *_ = fixture("fixed_camera", 31.7)
    if constant_pose:
        for row in data["robot_track"]:
            row["pose"] = deepcopy(data["robot_track"][0]["pose"])
    block = HandEyeTimeCalibration(parameters=parameters)
    result = block.execute({"motion": data})
    assert result is not None and not result.passed, block.error
    report = result.outputs["report"]
    assert block.state == "fail"
    assert report["status"] == "search_rejected" and report["failed_gates"] == [reason]
    for key in ("offset_ms", "mount_to_gripper", "station_to_base", "correction"):
        assert result.outputs[key] is NO_VALUE
        assert not block.current_emissions.get(key)
    costs = [row["weighted_closure_rms_mm"] for row in report["profile"]]
    assert len(costs) == block.parameters["grid_samples"]
    assert all((cost is None) == constant_pose for cost in costs)
    assert result.graphics["Timing search"].shape == (300, 640, 3)
    if reason == "hand_eye_timing_search_boundary":
        assert report["offset_ms"] == parameters["max_offset_ms"]
    elif reason == "hand_eye_timing_search_ambiguous":
        assert report["profile_separation_mm"] < report["minimum_profile_separation_mm"]
