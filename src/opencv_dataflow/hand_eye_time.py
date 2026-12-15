"""Estimate a constant image-to-robot timestamp correction from moving captures."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation, Slerp

from .core import Block, Port, Result
from .geometry3d_common import pose_record
from .hand_eye import _transforms
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .robot_world import ARRANGEMENTS, closure, fit_joint, split_report


def _stamps(records, label):
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValidationError(f"{label} must be a list of records")
    stamps = [record.get("stamp_ns") for record in records]
    if any(type(stamp) is not int or not 0 < stamp < 2**63 for stamp in stamps):
        raise ValidationError(f"{label} require positive integer nanosecond stamps")
    if any(after <= before for before, after in zip(stamps, stamps[1:])):
        raise ValidationError(f"{label} stamps must increase strictly within one run")
    return stamps


def _prepare(data, frames, bounds, max_gap_ms):
    if not isinstance(data, dict) or data.get("schema") != "hand_eye_motion_v1":
        raise ValidationError("Expected a hand_eye_motion_v1 observation set")
    for key in ("run_id", "clock_domain"):
        value = data.get(key)
        if not isinstance(value, str) or not 1 <= len(value) <= 128 or value.strip() != value:
            raise ValidationError(f"Declare {key} for the common acquisition timeline")
    track, observations = data.get("robot_track"), data.get("observations")
    robot_ns = _stamps(track, "Robot track")
    image_ns = _stamps(observations, "Image observations")
    if not 3 <= len(robot_ns) <= 10000 or not 5 <= len(image_ns) <= 128:
        raise ValidationError("Use 3–10000 robot poses and 5–128 image observations")
    if any(row.get("run_id") != data["run_id"] for row in track + observations):
        raise ValidationError("Every record must belong to the declared run")
    ids = [row.get("id") for row in observations]
    if any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValidationError("Use unique, nonempty image observation IDs")
    roles = [row.get("role") for row in observations]
    if any(role not in ("train", "held_out") for role in roles):
        raise ValidationError("Assign every view to train or held_out")
    train = np.asarray([role == "train" for role in roles])
    if not 4 <= train.sum() <= 64 or not 1 <= (~train).sum() <= 64:
        raise ValidationError("Require 4–64 training and 1–64 held-out views")
    gripper, base, target, camera = frames
    robots = _transforms([row.get("pose") for row in track], gripper, base, "m")
    boards = _transforms([row.get("pose") for row in observations], target, camera, "m")
    # Subtract the epoch as integers before conversion. Epoch-scale floats lose nanoseconds.
    epoch = robot_ns[0]
    robot_ms = np.array([(stamp - epoch) / 1e6 for stamp in robot_ns])
    image_ms = np.array([(stamp - epoch) / 1e6 for stamp in image_ns])
    start, end = image_ms + bounds[0], image_ms + bounds[1]
    if start.min() < robot_ms[0] or end.max() > robot_ms[-1]:
        raise ValidationError("Robot feedback must bracket every view over the full offset range")
    gaps = np.diff(robot_ms) > max_gap_ms
    for first, last in zip(start, end, strict=True):
        if np.any(gaps & (robot_ms[:-1] < last) & (robot_ms[1:] > first)):
            raise ValidationError("Robot feedback gap crosses a candidate acquisition time")
    robots[:, :3, 3] *= 1000
    boards[:, :3, 3] *= 1000
    rotations = Slerp(robot_ms, Rotation.from_matrix(robots[:, :3, :3]))

    def interpolate(query):
        matrices = np.tile(np.eye(4), (len(query), 1, 1))
        matrices[:, :3, :3] = rotations(query).as_matrix()
        matrices[:, :3, 3] = np.column_stack(
            [np.interp(query, robot_ms, coordinate) for coordinate in robots[:, :3, 3].T]
        )
        return matrices

    return interpolate, image_ms, boards, train


def _fit_offset(interpolate, timestamps, boards, p):
    """Profile the training cost over time, refitting the two rigid transforms each time."""
    weight = p["rotation_weight_mm"]
    grid = np.linspace(p["min_offset_ms"], p["max_offset_ms"], int(p["grid_samples"]))
    results = {}

    def objective(offset):
        if offset not in results:
            robots = interpolate(timestamps + offset)
            mount, station, fit, _ = fit_joint(
                robots, boards, weight, int(p["maximum_evaluations"])
            )
            if not fit.success:
                raise ValidationError("Spatial fit did not converge at a candidate timestamp")
            translation, angular = closure(robots, boards, mount, station)
            cost = float(
                np.sqrt(
                    np.mean(
                        np.sum(translation**2, axis=1)
                        + (Rotation.from_matrix(angular).magnitude() * weight) ** 2
                    )
                )
            )
            results[offset] = (cost, mount, station)
        return results[offset][0]

    costs = np.array([objective(float(offset)) for offset in grid])
    best = int(np.argmin(costs))
    if best in (0, len(grid) - 1):
        raise ValidationError(
            "Best timestamp correction is at the search limit; check timing and motion"
        )
    lower, upper = float(grid[best - 1]), float(grid[best + 1])
    optimized = minimize_scalar(
        objective, bounds=(lower, upper), method="bounded", options={"xatol": 0.001, "maxiter": 32}
    )
    if not optimized.success:
        raise ValidationError("Timestamp correction did not converge")
    offset = min((float(optimized.x), float(grid[best])), key=objective)
    score, mount, station = results[offset]
    # Require an isolated minimum in the sampled profile and a cost increase one grid step away.
    # This also rejects motion whose time shift can be absorbed into the extrinsics.
    candidates = costs[np.abs(np.arange(len(grid)) - best) > 1]
    step = float(grid[1] - grid[0])
    separation = (
        min(
            float(candidates.min()),
            objective(max(float(grid[0]), offset - step)),
            objective(min(float(grid[-1]), offset + step)),
        )
        - score
    )
    if separation < p["min_profile_separation_mm"]:
        raise ValidationError("Timestamp correction is ambiguous with this motion and search range")
    return offset, mount, station, grid, costs, separation


class HandEyeTimeCalibration(Block):
    type_id = "calibration.hand_eye_time_offset"
    title = "Calibrate hand–eye timing from motion"
    category = "Calibration"
    block_type, subtype = "Calibration", "Robot coordinates"
    inputs = (Port("motion", "data", required=False, required_when_connected=True),)
    outputs = (
        Port("offset_ms", "number", required=False),
        Port("mount_to_gripper", "data", required=False, visual_type="pose"),
        Port("station_to_base", "data", required=False, visual_type="pose"),
        Port("report", "data"),
        Port("correction", "data", required=False),
    )
    defaults = dict(
        path="",
        arrangement="fixed_camera",
        gripper_frame="tool0",
        base_frame="base_link",
        target_frame="charuco_board",
        camera_frame="camera_optical_frame",
        min_offset_ms=-80.0,
        max_offset_ms=80.0,
        max_robot_gap_ms=25.0,
        grid_samples=17,
        minimum_unused_views=3,
        min_profile_separation_mm=0.05,
        rotation_weight_mm=100.0,
        maximum_evaluations=100,
        max_translation_rms_mm=2.0,
        max_rotation_rms_degrees=1.0,
    )
    parameter_choices = {"arrangement": ARRANGEMENTS}
    parameter_ranges = {
        "min_offset_ms": NumericRange(-1000, 1000),
        "max_offset_ms": NumericRange(-1000, 1000),
        "max_robot_gap_ms": NumericRange(0.1, 1000),
        "grid_samples": NumericRange(7, 33, whole=True),
        "minimum_unused_views": NumericRange(1, 64, whole=True),
        "min_profile_separation_mm": NumericRange(0.001, 100),
        "rotation_weight_mm": NumericRange(1, 1000),
        "maximum_evaluations": NumericRange(10, 300, whole=True),
        "max_translation_rms_mm": NumericRange(0.001, 100),
        "max_rotation_rms_degrees": NumericRange(0.001, 30),
    }
    parameter_help = {
        "path": "Optional project-relative hand_eye_motion_v1 JSON file instead of a motion input.",
        "min_offset_ms": "Robot lookup time = camera header stamp + estimated offset.",
        "max_robot_gap_ms": "Largest robot feedback gap permitted across any search interval.",
        "min_profile_separation_mm": "Minimum training cost rise away from the best offset.",
    }
    output_help = {
        "offset_ms": "Approved correction in milliseconds.",
        "correction": "Approved correction and its declared clock for Pose at capture time.",
        "report": "Offset search profile, fit errors and independent held-out closure.",
    }
    project_path_parameters = ("path",)
    process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("Enter a JSON path or leave it empty", "path")
        if not p["min_offset_ms"] < p["max_offset_ms"]:
            raise ValidationError("Offset search minimum must precede the maximum")
        frames = [p[f"{name}_frame"] for name in ("gripper", "base", "target", "camera")]
        if (
            any(not isinstance(frame, str) or not frame.strip() for frame in frames)
            or len(set(frames)) != 4
        ):
            raise ValidationError("Use four distinct named frames")

    def process(self, inputs):
        p = self.parameters
        data = inputs.get("motion")
        if p["path"]:
            if data is not None:
                raise ValidationError("Supply one motion input or one observations file")
            path = Path(p["path"])
            if not path.is_absolute():
                if self.project_dir is None:
                    raise ValidationError("Save the project before using a relative motion path")
                path = self.project_dir / path
            with path.open("rb") as stream:
                raw = stream.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise ValidationError("Motion observations file exceeds 8 MiB")
            data = json.loads(raw)
        frames = tuple(p[f"{name}_frame"] for name in ("gripper", "base", "target", "camera"))
        interpolate, times, boards, train = _prepare(
            data, frames, (p["min_offset_ms"], p["max_offset_ms"]), p["max_robot_gap_ms"]
        )
        if (~train).sum() < p["minimum_unused_views"]:
            raise ValidationError("Add independent held-out views for this accuracy gate")
        moving_camera = p["arrangement"] == "robot_mounted_camera"
        if moving_camera:
            boards = np.linalg.inv(boards)
        offset, mount, station, grid, costs, separation = _fit_offset(
            interpolate, times[train], boards[train], p
        )
        robots = interpolate(times + offset)
        reports = {
            name: split_report((robots[mask], boards[mask], None), mount, station)
            for name, mask in (("fit", train), ("heldout", ~train))
        }
        for split, mask in (("fit", train), ("heldout", ~train)):
            rows = (
                row for row, selected in zip(data["observations"], mask, strict=True) if selected
            )
            for report_row, source in zip(reports[split]["samples"], rows, strict=True):
                report_row.update(
                    id=source["id"],
                    image_stamp_ns=source["stamp_ns"],
                    robot_query_stamp_ns=source["stamp_ns"] + round(offset * 1e6),
                )
        failed = [
            f"hand_eye_timing_{split}_{metric}"
            for split, report in reports.items()
            for metric in ("translation_rms_mm", "rotation_rms_degrees")
            if report[metric] > p[f"max_{metric}"]
        ]
        gripper, base, target, camera = frames
        mount_source, station_source = (camera, target) if moving_camera else (target, camera)
        mount[:3, 3] /= 1000
        station[:3, 3] /= 1000
        report = dict(
            model="hand_eye_time_offset_report_v1",
            arrangement=p["arrangement"],
            run_id=data["run_id"],
            clock_domain=data["clock_domain"],
            offset_ms=offset,
            convention="robot_query_time=image_acquisition_time+offset",
            profile_separation_mm=separation,
            profile=[
                dict(offset_ms=float(x), weighted_closure_rms_mm=float(y))
                for x, y in zip(grid, costs, strict=True)
            ],
            held_out_views_used_in_fit=0,
            failed_gates=failed,
            **reports,
        )
        correction = {
            "model": "pose_time_correction_v1",
            "clock": data["clock_domain"],
            "run_id": data["run_id"],
            "offset_ms": offset,
        }
        return Result(
            dict(
                offset_ms=offset if not failed else NO_VALUE,
                mount_to_gripper=pose_record(mount, mount_source, gripper, "m")
                if not failed
                else NO_VALUE,
                station_to_base=pose_record(station, station_source, base, "m")
                if not failed
                else NO_VALUE,
                report=report,
                correction=correction if not failed else NO_VALUE,
            ),
            passed=not failed,
            fail_reasons=failed,
            message=(
                f"Offset {offset:+.3f} ms, held-out closure "
                f"{reports['heldout']['translation_rms_mm']:.4g} mm"
            ),
        )
