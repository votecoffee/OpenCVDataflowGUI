"""Regression checks for capture-time pose interpolation and timestamp holds."""

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.tickets import TicketClock

EPOCH = 1_760_000_000_000_000_017


def pose(angle, z):
    c, s = np.cos(angle), np.sin(angle)
    return [[c, -s, 0, 10], [s, c, 0, 20], [0, 0, 1, z], [0, 0, 0, 1]]


def tool(**parameters):
    trajectory = {
        "model": "pose_track_v1",
        "clock": "depth_clock",
        "source_frame": "flange",
        "target_frame": "base",
        "units": "mm",
        "samples": [
            {"timestamp_ns": EPOCH, "source_to_target": pose(0, 20)},
            {"timestamp_ns": EPOCH + 20_000_000, "source_to_target": pose(np.pi / 2, 40)},
        ],
    }
    return builtin_registry().create(
        "calibration.pose_at_capture_time", parameters={"trajectory": trajectory, **parameters}
    )


def test_pose_tracks_recorded_depth_ticket_and_uses_integer_epoch_deltas():
    block = tool(offset_ms=5, maximum_gap_ms=20)
    stamp = EPOCH + 5_000_001
    ticket = TicketClock().issue("capture")
    result = block.execute(
        {
            "capture": ValuePacket(
                np.ones((3, 4), np.uint16),
                {
                    "ticket": ticket,
                    "recorded_rgbd": {"clock": "depth_clock", "timestamp_ns": stamp},
                },
            )
        }
    )
    assert result is not None and result.passed, block.error
    report = result.outputs["report"]
    assert report["status"] == "interpolated"
    assert report["query_timestamp_ns"] == EPOCH + 10_000_001
    assert report["gap_ns"] == 20_000_000
    fraction = 10_000_001 / 20_000_000
    actual = result.outputs["pose"]
    np.testing.assert_allclose(
        actual["source_to_target"], pose(np.pi / 2 * fraction, 20 + 20 * fraction), atol=1e-10
    )
    assert (actual["source_frame"], actual["target_frame"], actual["units"]) == (
        "flange",
        "base",
        "mm",
    )
    assert result.payloads["pose"]["ticket"] == ticket
    assert result.payloads["accepted_capture"]["ticket"] == ticket
    np.testing.assert_array_equal(result.outputs["accepted_capture"], np.ones((3, 4), np.uint16))


def test_exact_sample_is_accepted_with_zero_allowed_gap():
    block = tool(maximum_gap_ms=0)
    result = block.execute({"capture": {"clock": "depth_clock", "timestamp_ns": EPOCH}})
    assert result is not None and result.passed
    assert result.outputs["report"]["gap_ns"] == 0
    assert result.outputs["report"]["status"] == "exact"
    assert result.outputs["pose"]["source_to_target"] == pose(0, 20)


@pytest.mark.parametrize(
    "clock,stamp,gap,reason",
    [
        ("other", EPOCH + 1, 20, "pose_clock_mismatch"),
        ("depth_clock", EPOCH + 20_000_001, 20, "pose_outside_track"),
        ("depth_clock", EPOCH - 1, 20, "pose_outside_track"),
        ("depth_clock", EPOCH + 1, 19.999999, "pose_bracket_too_wide"),
        ("depth_clock", float(EPOCH), 20, "pose_timestamp_missing"),
    ],
)
def test_invalid_timing_holds_without_pose(clock, stamp, gap, reason):
    block = tool(maximum_gap_ms=gap)
    result = block.execute({"capture": {"clock": clock, "timestamp_ns": stamp}})
    assert result is not None and not result.passed, block.error
    assert result.outputs["pose"] is NO_VALUE
    assert result.outputs["accepted_capture"] is NO_VALUE
    assert result.outputs["report"]["status"] == reason
    assert result.fail_reasons[0]["code"] == reason


def test_wired_track_must_have_ordered_rigid_samples():
    block = tool()
    override = block.parameters["trajectory"].copy()
    override["samples"] = override["samples"][::-1]
    result = block.execute(
        {
            "capture": {"clock": "depth_clock", "timestamp_ns": EPOCH},
            "trajectory": override,
        }
    )
    assert result is None
    assert "must increase" in block.error


@pytest.mark.parametrize("clock", ["depth_clock", "other_clock"])
def test_fitted_offset_overrides_manual_setting_only_for_same_clock(clock):
    block = tool(offset_ms=500)
    result = block.execute(
        {
            "capture": {"clock": "depth_clock", "timestamp_ns": EPOCH},
            "correction": {
                "model": "pose_time_correction_v1",
                "clock": clock,
                "run_id": "fit",
                "offset_ms": 10,
            },
        }
    )
    assert result is not None, block.error
    report = result.outputs["report"]
    assert report["correction_run_id"] == "fit"
    if clock == "depth_clock":
        assert result.passed
        assert report["query_timestamp_ns"] == EPOCH + 10_000_000
        assert report["fraction"] == 0.5
    else:
        assert not result.passed
        assert report["status"] == "pose_correction_clock_mismatch"
        assert result.outputs["pose"] is NO_VALUE
        assert result.outputs["accepted_capture"] is NO_VALUE
