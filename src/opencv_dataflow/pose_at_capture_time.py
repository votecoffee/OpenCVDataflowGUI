"""Resolve a rigid pose on a recorded acquisition timeline."""

from bisect import bisect_left

import numpy as np

from .clock_alignment import map_clock_stamp, valid_clock_stamp, validate_clock_alignment
from .core import Block, Port, Result
from .geometry3d_common import pose_record, rigid
from .hand_eye_timing_file import OFFSET_RANGE, timing_offset, valid_timing_label
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE

_MAX_SAMPLES = 4096
_NS_PER_MS = 1_000_000


def _track(value):
    if not isinstance(value, dict) or value.get("model") != "pose_track_v1":
        raise ValidationError("Supply a pose_track_v1 record", "trajectory")
    clock, source, target = (value.get(key) for key in ("clock", "source_frame", "target_frame"))
    units, samples = value.get("units"), value.get("samples")
    if not all(valid_timing_label(item) for item in (clock, source, target)) or units not in (
        "m",
        "mm",
    ):
        raise ValidationError("Name the clock and frames and use m or mm", "trajectory")
    if not isinstance(samples, list) or not 1 <= len(samples) <= _MAX_SAMPLES:
        raise ValidationError(f"Provide 1–{_MAX_SAMPLES} timestamped poses", "trajectory")
    stamps, poses = [], []
    for sample in samples:
        ts = sample.get("timestamp_ns") if isinstance(sample, dict) else None
        if not valid_clock_stamp(ts) or (stamps and ts <= stamps[-1]):
            raise ValidationError(
                "Pose sample timestamps must increase in integer ns", "trajectory"
            )
        try:
            matrix = rigid(sample.get("source_to_target"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError(f"Invalid rigid pose at timestamp {ts}", "trajectory") from exc
        stamps.append(ts)
        poses.append(matrix)
    return clock, source, target, units, stamps, poses


def _interpolate(a, b, fraction):
    from scipy.spatial.transform import Rotation, Slerp

    rotation = Rotation.from_matrix(np.stack((a[:3, :3], b[:3, :3])))
    result = np.eye(4)
    result[:3, :3] = Slerp([0.0, 1.0], rotation)(fraction).as_matrix()
    result[:3, 3] = (1 - fraction) * a[:3, 3] + fraction * b[:3, 3]
    return result


def _hold(report, code, message):
    return Result(
        {"pose": NO_VALUE, "accepted_capture": NO_VALUE, "report": {**report, "status": code}},
        passed=False,
        fail_reasons=[{"code": code, "message": message}],
        message=message,
    )


class PoseAtCaptureTime(Block):
    type_id, title = "calibration.pose_at_capture_time", "Pose at capture time"
    category = block_type = "Calibration"
    subtype = "Robot coordinates"
    description = "Resolve a timestamped capture against bracketing recorded rigid poses."
    inputs = (
        Port("capture", "any"),
        Port("trajectory", "data", required=False, required_when_connected=True),
        Port("correction", "data", required=False, required_when_connected=True),
        Port("clock_alignment", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("pose", "data", required=False, visual_type="pose"),
        Port("accepted_capture", "any", required=False),
        Port("report", "data"),
    )
    defaults = {
        "trajectory": {
            "model": "pose_track_v1",
            "clock": "capture_clock",
            "source_frame": "flange",
            "target_frame": "robot_base",
            "units": "mm",
            "samples": [{"timestamp_ns": 0, "source_to_target": np.eye(4).tolist()}],
        },
        "offset_ms": 0.0,
        "maximum_gap_ms": 50.0,
    }
    parameter_ranges = {
        "offset_ms": OFFSET_RANGE,
        "maximum_gap_ms": NumericRange(0, 60_000),
    }
    parameter_help = {
        "trajectory": "Saved pose_track_v1 record to use when the trajectory port is unwired.",
        "offset_ms": "Offset added to capture time when the correction port is unwired.",
        "maximum_gap_ms": "Inclusive limit on the full bracket. Zero accepts exact timestamps.",
    }
    input_help = {
        "capture": "Recorded RGB-D image/depth, or data with clock and integer timestamp_ns.",
        "trajectory": "Optional pose_track_v1 on the lookup clock.",
        "correction": "Optional approved pose_time_correction_v1 from hand–eye timing.",
        "clock_alignment": "Optional calibrated conversion from capture clock to trajectory clock.",
    }
    output_help = {
        "pose": "Interpolated rigid transform. Withheld when timing evidence is insufficient.",
        "accepted_capture": "Original payload and capture, emitted only with a valid pose.",
        "report": "Capture time, query time, bracket, and status.",
    }
    payload_reference = "capture"
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _track(p["trajectory"])

    def process(self, inputs):
        p = self.parameters
        clock, source, target, units, stamps, poses = _track(
            inputs.get("trajectory", p["trajectory"])
        )
        capture = self.input_payloads["capture"].get("recorded_rgbd", inputs["capture"])
        capture = capture if isinstance(capture, dict) else {}
        capture_clock, timestamp = capture.get("clock"), capture.get("timestamp_ns")
        report = {"model": "pose_at_capture_time_v1", "trajectory_clock": clock}
        if not valid_timing_label(capture_clock) or not valid_clock_stamp(timestamp):
            return _hold(
                report, "pose_timestamp_missing", "Capture lacks a clock and integer timestamp"
            )
        report.update(capture_clock=capture_clock, capture_timestamp_ns=timestamp)
        if "clock_alignment" in inputs:
            alignment = inputs["clock_alignment"]
            validate_clock_alignment(alignment)
            report["clock_alignment_run_id"] = alignment["run_id"]
            if capture_clock != alignment["source_clock"] or clock != alignment["target_clock"]:
                return _hold(
                    report,
                    "pose_clock_alignment_mismatch",
                    "Alignment must map the capture clock to the trajectory clock",
                )
            if not alignment["first_source_ns"] <= timestamp <= alignment["last_source_ns"]:
                return _hold(
                    report,
                    "pose_clock_alignment_outside_interval",
                    "Capture stamp is outside the calibrated clock interval",
                )
            timestamp = map_clock_stamp(alignment, timestamp)
            report["aligned_timestamp_ns"] = timestamp
        elif capture_clock != clock:
            return _hold(
                report, "pose_clock_mismatch", "Capture and pose samples declare different clocks"
            )
        offset = p["offset_ms"]
        if "correction" in inputs:
            correction = inputs["correction"]
            offset = timing_offset(correction)
            report["correction_run_id"] = correction["run_id"]
            if correction["clock"] != clock:
                return _hold(
                    report,
                    "pose_correction_clock_mismatch",
                    "Timing correction belongs to a different declared clock",
                )
        query = timestamp + round(offset * _NS_PER_MS)
        report.update(query_timestamp_ns=query, offset_ms=offset)
        index = bisect_left(stamps, query)
        if index < len(stamps) and stamps[index] == query:
            matrix, before, after, fraction = poses[index], query, query, 0.0
            status = "exact"
        elif index == 0 or index == len(stamps):
            report.update(first_sample_ns=stamps[0], last_sample_ns=stamps[-1])
            return _hold(
                report, "pose_outside_track", "Capture query time is outside the pose track"
            )
        else:
            before, after = stamps[index - 1], stamps[index]
            # Differences are calculated before converting large timestamps to floats.
            gap = after - before
            report.update(before_ns=before, after_ns=after, gap_ns=gap)
            if gap > round(p["maximum_gap_ms"] * _NS_PER_MS):
                return _hold(
                    report, "pose_bracket_too_wide", "Pose bracket exceeds the allowed gap"
                )
            fraction = (query - before) / gap
            matrix = _interpolate(poses[index - 1], poses[index], fraction)
            status = "interpolated"
        report.update(
            status=status,
            before_ns=before,
            after_ns=after,
            gap_ns=after - before,
            fraction=fraction,
        )
        pose = pose_record(matrix, source, target, units, timing=report)
        return Result(
            {"pose": pose, "accepted_capture": inputs["capture"], "report": report},
            message=f"{status.capitalize()} pose at capture time",
        )
