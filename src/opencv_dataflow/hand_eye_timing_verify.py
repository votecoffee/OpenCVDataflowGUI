"""Check a fixed time correction and fixed spatial calibration on new motion."""

import numpy as np
from scipy.spatial.transform import Rotation

from .core import Block, Port, Result
from .hand_eye import _transforms
from .hand_eye_time import TIMING_FRAMES, _prepare, motion_frames, read_motion
from .hand_eye_timing_file import timing_offset, valid_timing_label
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .projection import profile_plot
from .result_graphics import ACCEPTED, REJECTED, review_label
from .robot_world import ARRANGEMENTS, split_report


def _pose_separation(first, second, lever_arm):
    displacement = first[:, :3, 3] - second[:, :3, 3]
    relative = first[:, :3, :3].transpose(0, 2, 1) @ second[:, :3, :3]
    angle = Rotation.from_matrix(relative).magnitude()
    return float(np.sqrt(np.mean(np.sum(displacement**2, axis=1) + (angle * lever_arm) ** 2)))


def _recorded_transform(value, source, target):
    pose = _transforms([value], source, target, "m")[0]
    pose[:3, 3] *= 1000
    return pose


class VerifyHandEyeTiming(Block):
    type_id, title = "calibration.verify_hand_eye_timing", "Verify hand–eye timing on new motion"
    category = block_type = "Calibration"
    subtype = "Robot coordinates"
    description = "Check an approved correction on independent captures with both poses fixed."
    inputs = (
        Port("correction", "data"),
        Port("mount_to_gripper", "data", visual_type="pose"),
        Port("station_to_base", "data", visual_type="pose"),
        Port("motion", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("correction", "data", required=False), Port("report", "data"))
    defaults = dict(
        path="",
        arrangement="fixed_camera",
        **TIMING_FRAMES,
        max_robot_gap_ms=25.0,
        probe_ms=5.0,
        min_pose_response_mm=0.5,
        rotation_weight_mm=100.0,
        max_translation_error_mm=2.0,
        max_rotation_error_degrees=0.4,
    )
    parameter_choices = {"arrangement": ARRANGEMENTS}
    parameter_ranges = {
        "max_robot_gap_ms": NumericRange(0.1, 1000),
        "probe_ms": NumericRange(0.01, 250),
        "min_pose_response_mm": NumericRange(0.001, 100),
        "rotation_weight_mm": NumericRange(1, 1000),
        "max_translation_error_mm": NumericRange(0.001, 100),
        "max_rotation_error_degrees": NumericRange(0.001, 30),
    }
    parameter_help = {
        "path": "Project-relative hand_eye_motion_v1 JSON file instead of a motion input.",
        "probe_ms": "Sample robot poses this far before and after the corrected capture times.",
        "min_pose_response_mm": "Minimum weighted RMS pose change in each probe direction.",
        "rotation_weight_mm": "Convert probe rotation in radians to a displacement in millimeters.",
        "max_translation_error_mm": "Maximum allowed translation closure error at any view.",
        "max_rotation_error_degrees": "Maximum allowed rotation closure error at any view.",
    }
    input_help = {
        "motion": "Independent recording with every view marked held_out.",
        "correction": "Approved time correction with calibration run ID and clock.",
        "mount_to_gripper": "Target-to-tool for fixed camera, camera-to-tool for wrist camera.",
        "station_to_base": "Camera-to-base for fixed camera, target-to-base for wrist camera.",
    }
    output_help = {
        "correction": "The original correction, emitted only after successful verification.",
        "report": "Per-view closure, timestamps, motion response and verification outcome.",
    }
    project_path_parameters = ("path",)
    process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("Enter a JSON path or leave it empty", "path")
        motion_frames(p)

    def _early_hold(self, report, code, message):
        report.update(status=code, failed_gates=[code])
        return Result(
            {"correction": NO_VALUE, "report": report},
            passed=False,
            fail_reasons=[{"code": code, "message": message}],
            message=message,
        )

    def process(self, inputs):
        p = self.parameters
        correction = inputs["correction"]
        offset = timing_offset(correction)
        data = read_motion(self, inputs)
        run, clock = data.get("run_id"), data.get("clock_domain")
        if not valid_timing_label(run) or not valid_timing_label(clock):
            raise ValidationError("Declare a verification run ID and clock domain")
        report = dict(
            model="hand_eye_timing_verification_v1",
            calibration_run_id=correction["run_id"],
            verification_run_id=run,
            calibration_clock=correction["clock"],
            verification_clock=clock,
            offset_ms=offset,
            arrangement=p["arrangement"],
        )
        if run == correction["run_id"]:
            return self._early_hold(
                report, "timing_verification_same_run", "Use captures from a new recording"
            )
        if clock != correction["clock"]:
            return self._early_hold(
                report, "timing_verification_clock_mismatch", "The verification clock differs"
            )
        probe = p["probe_ms"]
        offset_ns = round(offset * 1e6)
        lookup_ms = offset_ns / 1e6
        frames = motion_frames(p)
        interpolate, times, boards, _ = _prepare(
            data,
            frames,
            (lookup_ms - probe, lookup_ms + probe),
            p["max_robot_gap_ms"],
            verification=True,
        )
        gripper, base, target, camera = frames
        moving_camera = p["arrangement"] == "robot_mounted_camera"
        mount_frame, station_frame = (camera, target) if moving_camera else (target, camera)
        mount = _recorded_transform(inputs["mount_to_gripper"], mount_frame, gripper)
        station = _recorded_transform(inputs["station_to_base"], station_frame, base)
        if moving_camera:
            boards = np.linalg.inv(boards)

        query = times + lookup_ms
        robots = interpolate(query)
        measured = split_report((robots, boards, None), mount, station)
        observed = data["observations"]
        for sample, row in zip(measured["samples"], observed, strict=True):
            sample.update(
                id=row["id"],
                image_stamp_ns=row["stamp_ns"],
                robot_query_stamp_ns=row["stamp_ns"] + offset_ns,
            )

        lever = p["rotation_weight_mm"]
        nominal = robots @ mount
        earlier = _pose_separation(nominal, interpolate(query - probe) @ mount, lever)
        later = _pose_separation(nominal, interpolate(query + probe) @ mount, lever)
        minimum = p["min_pose_response_mm"]
        translations = np.asarray([row["translation_error_mm"] for row in measured["samples"]])
        rotations = np.asarray([row["rotation_error_degrees"] for row in measured["samples"]])
        translation_limit = p["max_translation_error_mm"]
        rotation_limit = p["max_rotation_error_degrees"]
        report.update(
            **measured,
            maximum_translation_error_mm=float(translations.max()),
            maximum_rotation_error_degrees=float(rotations.max()),
            translation_limit_mm=translation_limit,
            rotation_limit_degrees=rotation_limit,
            motion_probe={
                "delta_ms": probe,
                "earlier_response_mm": earlier,
                "later_response_mm": later,
                "minimum_response_mm": minimum,
                "rotation_weight_mm": lever,
            },
        )
        failures = []
        if min(earlier, later) < minimum:
            failures.append("timing_verification_insufficient_motion")
        if report["maximum_translation_error_mm"] > translation_limit:
            failures.append("timing_verification_translation")
        if report["maximum_rotation_error_degrees"] > rotation_limit:
            failures.append("timing_verification_rotation")
        passed = not failures
        if passed:
            status, message = "verified", "Fixed timing meets the verification limits"
        elif failures == ["timing_verification_insufficient_motion"]:
            status, message = "insufficient_motion", "Motion is too small to verify timing"
        else:
            status, message = "closure_rejected", "Fixed timing or geometry exceeds closure limits"
        report.update(status=status, failed_gates=failures)
        graphics = {}
        if self.capture_graphics:
            values = np.column_stack(
                (translations / translation_limit, rotations / rotation_limit, np.ones(len(times)))
            )
            chart = profile_plot(
                values,
                np.ones(len(times), dtype=bool),
                ("Translation", "Rotation", "Limit"),
                "view index",
                "fraction of limit",
            )
            labels = {
                "verified": "Verified",
                "insufficient_motion": "Too little motion",
                "closure_rejected": "Closure rejected",
            }
            review_label(chart, labels[status], (440, 289), ACCEPTED if passed else REJECTED)
            graphics["Fixed timing closure"] = chart
        return Result(
            {"correction": correction if passed else NO_VALUE, "report": report},
            passed=passed,
            fail_reasons=failures,
            message=message,
            graphics=graphics,
        )
