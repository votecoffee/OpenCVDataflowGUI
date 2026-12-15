"""Timestamp calibration and guarded lookup across independent clock epochs."""

import json
from fractions import Fraction
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.clock_alignment import CalibrateClockAlignment, map_clock_stamp
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.pose_at_capture_time import PoseAtCaptureTime

CASE = Path(__file__).resolve().parents[1] / "examples/applications/clock_aligned_rgbd"
CAMERA_EPOCH = 9_100_000_000_000_000_019
ROBOT_EPOCH = 1_770_000_000_000_000_017


def triggers(ppm=450):
    rate = 1 + Fraction(ppm, 10**6)
    return {
        "schema": "clock_trigger_pairs_v1",
        "run_id": "shared_events",
        "source_clock": "camera_clock",
        "target_clock": "robot_clock",
        "pairs": [
            {
                "id": f"event_{second}",
                "source_ns": CAMERA_EPOCH + second * 10**9,
                "target_ns": ROBOT_EPOCH + round(second * 10**9 * rate),
                "role": "held_out" if second in (2, 8) else "train",
            }
            for second in range(0, 11, 2)
        ],
    }


@pytest.mark.parametrize("ppm", [450, 0, -450])
def test_fit_preserves_nanoseconds_between_separate_large_epochs(ppm):
    fit = CalibrateClockAlignment()
    result = fit.execute({"pairs": triggers(ppm)})
    assert result and result.passed, fit.error
    report = result.outputs["report"]
    assert report["drift_ppm"] == ppm
    assert report["training"]["sample_count"] == 4
    assert report["heldout"]["sample_count"] == 2
    assert report["heldout"]["max_error_ns"] == 0
    alignment = result.outputs["alignment"]
    for delta in (1, 3_000_000_019, 9_999_999_998):
        stamp = map_clock_stamp(alignment, CAMERA_EPOCH + delta)
        assert stamp == ROBOT_EPOCH + delta + round(Fraction(delta * ppm, 10**6))
    assert "Clock alignment residuals" in result.graphics


@pytest.mark.parametrize(
    ("setting", "value", "reason"),
    [
        ("min_span_ms", 15_000, "clock_alignment_short_interval"),
        ("max_drift_ppm", 100, "clock_alignment_rate_limit"),
    ],
)
def test_fit_withholds_alignment_outside_qualification_limits(setting, value, reason):
    result = CalibrateClockAlignment(parameters={setting: value}).execute({"pairs": triggers()})
    assert result and not result.passed
    assert result.outputs["alignment"] is NO_VALUE
    assert result.outputs["report"]["failed_gates"] == [reason]


def test_heldout_outlier_is_reported_without_affecting_the_fitted_rate():
    data = triggers()
    data["pairs"][1]["target_ns"] += 250_000
    fit = CalibrateClockAlignment()
    result = fit.execute({"pairs": data})
    assert result and not result.passed
    assert result.outputs["alignment"] is NO_VALUE
    report = result.outputs["report"]
    assert report["failed_gates"] == ["clock_alignment_heldout_residual"]
    assert report["drift_ppm"] == 450
    sample = report["samples"][1]
    assert sample["residual_ns"] == -250_000 and sample["id"] == "event_2"


def test_invalid_pair_identity_and_clock_order_are_rejected():
    fit = CalibrateClockAlignment()
    data = triggers()
    data["pairs"][1]["id"] = data["pairs"][0]["id"]
    assert fit.execute({"pairs": data}) is None
    assert "unique event ID" in fit.error
    data = triggers()
    data["pairs"][1]["target_ns"] = data["pairs"][0]["target_ns"]
    assert fit.execute({"pairs": data}) is None
    assert "strictly increasing" in fit.error


def test_pose_lookup_can_apply_a_separate_offset_after_clock_conversion():
    result = CalibrateClockAlignment().execute({"pairs": triggers()})
    alignment = result.outputs["alignment"]
    stamp = CAMERA_EPOCH + 5_000_000_019
    converted = map_clock_stamp(alignment, stamp)
    corrected = converted + 500_000
    trajectory = {
        "model": "pose_track_v1",
        "clock": "robot_clock",
        "source_frame": "tool",
        "target_frame": "base",
        "units": "mm",
        "samples": [{"timestamp_ns": corrected, "source_to_target": np.eye(4).tolist()}],
    }
    pose = PoseAtCaptureTime(parameters={"trajectory": trajectory, "maximum_gap_ms": 0})
    capture = {"clock": "camera_clock", "timestamp_ns": stamp}
    correction = {
        "model": "pose_time_correction_v1",
        "clock": "robot_clock",
        "run_id": "measured_pipeline_delay",
        "offset_ms": 0.5,
    }
    inputs = {"capture": capture, "clock_alignment": alignment, "correction": correction}
    resolved = pose.execute(inputs)
    assert resolved and resolved.passed, pose.error
    report = resolved.outputs["report"]
    assert report["capture_timestamp_ns"] == stamp
    assert report["aligned_timestamp_ns"] == converted
    assert report["query_timestamp_ns"] == corrected
    assert resolved.outputs["accepted_capture"] == capture

    capture["clock"] = "unrelated_clock"
    rejected = pose.execute(inputs)
    assert rejected and not rejected.passed
    assert rejected.outputs["report"]["status"] == "pose_clock_alignment_mismatch"
    assert rejected.outputs["pose"] is NO_VALUE


def test_relocated_rgbd_replay_guards_track_gap_clock_interval_and_bad_fit(tmp_path):
    copy = tmp_path / "case"
    copytree(CASE, copy)
    saved = tmp_path / "copied.json"
    with ProjectSession.open(copy / "clock_aligned_robot_frame.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        blocks = graph.blocks
        for _ in range(2):
            graph.run()
            assert blocks["verdict"].state == "pass"
            assert blocks["align"].last_result.outputs["report"]["drift_ppm"] == 450
            source = blocks["replay"].current_emissions["depth"][0]
            accepted = blocks["sync"].current_emissions["accepted_capture"][0]
            assert accepted.payload["ticket"] == source.payload["ticket"]
            assert accepted.payload["recorded_rgbd"] == source.payload["recorded_rgbd"]
        for expected in ("pose_bracket_too_wide", "pose_clock_alignment_outside_interval"):
            graph.run()
            assert blocks["sync"].last_result.outputs["report"]["status"] == expected
            assert not blocks["measurement"].current_emissions
            assert not blocks["verdict"].current_emissions
        assert graph.sources_exhausted()

    path = copy / "assets/trigger_pairs.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["pairs"][2]["target_ns"] += 250_000
    path.write_text(json.dumps(data), encoding="utf-8")
    with ProjectSession.open(saved) as session:
        session.graph.run()
        blocks = session.graph.blocks
        assert blocks["align"].state == "fail"
        assert not blocks["sync"].current_emissions
        assert not blocks["verdict"].current_emissions
