"""Verify a fixed calibration against independent motion and guarded replay."""

from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.geometry3d_common import pose_matrix, pose_record
from opencv_dataflow.hand_eye_timing_verify import VerifyHandEyeTiming
from opencv_dataflow.payloads import NO_VALUE

CASE = Path(__file__).resolve().parents[1] / "examples/applications/charuco_timing"
EPOCH = 1_770_000_000_000_000_017


def inputs_for(arrangement, *, excess_delay_ns=0, stationary=False):
    wrist = arrangement == "robot_mounted_camera"
    mount = pose_matrix(np.eye(3), [0.03, 0.01, 0.02])
    station = pose_matrix(np.eye(3), [0.0, 0.07, 1.0 if not wrist else 0.3])

    def gripper(ns):
        return pose_matrix(np.eye(3), [0.1 + (0.0 if stationary else 0.8 * ns / 1e9), 0, 0.6])

    def board(ns):
        relative = np.linalg.inv(station) @ gripper(ns) @ mount
        return np.linalg.inv(relative) if wrist else relative

    run = "independent_measurement"
    return {
        "correction": {
            "model": "pose_time_correction_v1",
            "clock": "rig_clock",
            "run_id": "calibration_motion",
            "offset_ms": 7.0,
        },
        "mount_to_gripper": pose_record(
            mount, "camera_optical_frame" if wrist else "charuco_board", "tool0", "m"
        ),
        "station_to_base": pose_record(
            station, "charuco_board" if wrist else "camera_optical_frame", "base_link", "m"
        ),
        "motion": {
            "schema": "hand_eye_motion_v1",
            "run_id": run,
            "clock_domain": "rig_clock",
            "robot_track": [
                {
                    "stamp_ns": EPOCH + ns,
                    "run_id": run,
                    "pose": pose_record(gripper(ns), "tool0", "base_link", "m"),
                }
                for ns in range(0, 280_000_001, 10_000_000)
            ],
            "observations": [
                {
                    "id": f"sample_{index}",
                    "stamp_ns": EPOCH + ns - 7_000_000 - excess_delay_ns,
                    "role": "held_out",
                    "run_id": run,
                    "pose": pose_record(board(ns), "charuco_board", "camera_optical_frame", "m"),
                }
                for index, ns in enumerate(range(25_000_000, 230_000_000, 40_000_000))
            ],
        },
    }


@pytest.mark.parametrize("arrangement", ["fixed_camera", "robot_mounted_camera"])
def test_fixed_pose_check_preserves_offset_and_integer_capture_stamps(arrangement):
    tool = VerifyHandEyeTiming(parameters={"arrangement": arrangement})
    inputs = inputs_for(arrangement)
    result = tool.execute(inputs)
    assert result is not None and result.passed, tool.error
    assert result.outputs["correction"] == inputs["correction"]
    report = result.outputs["report"]
    assert report["status"] == "verified"
    assert report["maximum_translation_error_mm"] < 1e-9
    assert report["motion_probe"]["later_response_mm"] == pytest.approx(4)
    assert [row["robot_query_stamp_ns"] for row in report["samples"]] == [
        row["stamp_ns"] + 7_000_000 for row in inputs["motion"]["observations"]
    ]
    assert "Fixed timing closure" in result.graphics


def test_misdated_recording_and_stationary_motion_withhold_the_correction():
    tool = VerifyHandEyeTiming()
    good = tool.execute(inputs_for("fixed_camera"))
    assert good and good.passed
    delayed = tool.execute(inputs_for("fixed_camera", excess_delay_ns=14_000_000))
    assert delayed and not delayed.passed
    assert delayed.outputs["correction"] is NO_VALUE
    assert not tool.current_emissions.get("correction")
    assert delayed.outputs["report"]["maximum_translation_error_mm"] == pytest.approx(11.2)
    assert delayed.fail_reasons[0]["code"] == "timing_verification_translation"

    stationary = tool.execute(inputs_for("fixed_camera", stationary=True))
    assert stationary and not stationary.passed
    assert stationary.outputs["correction"] is NO_VALUE
    assert stationary.outputs["report"]["status"] == "insufficient_motion"
    assert stationary.outputs["report"]["maximum_translation_error_mm"] < 1e-9


@pytest.mark.parametrize(
    ("key", "value", "status"),
    [
        ("run_id", "calibration_motion", "timing_verification_same_run"),
        ("clock_domain", "changed_clock", "timing_verification_clock_mismatch"),
    ],
)
def test_verification_requires_a_distinct_run_with_the_same_declared_clock(key, value, status):
    tool = VerifyHandEyeTiming()
    inputs = inputs_for("fixed_camera")
    inputs["motion"][key] = value
    result = tool.execute(inputs)
    assert result and not result.passed
    assert result.outputs["report"]["status"] == status
    assert result.outputs["correction"] is NO_VALUE


def test_every_view_must_be_outside_the_fit_and_robot_feedback_covers_the_probe():
    tool = VerifyHandEyeTiming()
    inputs = inputs_for("fixed_camera")
    inputs["motion"]["observations"][0]["role"] = "train"
    assert tool.execute(inputs) is None
    assert "held_out" in tool.error

    inputs = inputs_for("fixed_camera")
    del inputs["motion"]["robot_track"][2:6]
    assert tool.execute(inputs) is None
    assert "gap crosses" in tool.error


def test_relocated_saved_example_distinguishes_shift_and_insufficient_motion(tmp_path):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "copied.json"
    with ProjectSession.open(case / "verify_fixed_timing.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        assert session.run(all_images=True)["complete"]
        for name, status in (
            ("stable", "verified"),
            ("drift", "closure_rejected"),
            ("stationary", "insufficient_motion"),
        ):
            block = graph.blocks[name]
            report = block.last_result.outputs["report"]
            assert report["status"] == status
            assert report["sample_count"] == 14
            assert "Fixed timing closure" in block.last_graphics
            assert bool(block.current_emissions.get("correction")) == (name == "stable")
