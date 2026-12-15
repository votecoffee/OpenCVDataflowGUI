"""Teach one conveyor translation from multiple passes with separate origins."""

from collections import defaultdict

import numpy as np

from .capture_timing import recorded_json
from .core import Block, Port, Result
from .hand_eye_timing_file import valid_timing_label
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, check_spatial
from .projection import profile_plot
from .result_graphics import ACCEPTED, REJECTED, review_label
from .selection import region_size


def _check_grid(record):
    size = list(region_size({"model": "image_region_v1", "image_size": record.get("image_size")}))
    if "spatial" in record:
        if not isinstance(record["spatial"], dict):
            raise ValidationError("The conveyor coordinate frame must be a spatial record")
        check_spatial({"spatial": record["spatial"]}, size)
    return size


def conveyor_motion_vector(record):
    if (
        not isinstance(record, dict)
        or record.get("model") != "conveyor_motion_v1"
        or not valid_timing_label(record.get("run_id"))
    ):
        raise ValidationError("Supply an approved conveyor_motion_v1 calibration")
    _check_grid(record)
    vector = np.asarray(record.get("pixels_per_count"), dtype=float)
    if vector.shape != (2,) or not 0 < np.hypot(*vector) < np.inf:
        raise ValidationError("Conveyor calibration requires a finite nonzero motion vector")
    return vector


def _observations(record):
    if not isinstance(record, dict) or record.get("schema") != "conveyor_motion_observations_v1":
        raise ValidationError("Expected conveyor_motion_observations_v1 teaching data")
    if not valid_timing_label(record.get("run_id")):
        raise ValidationError("Declare the conveyor teaching run ID")
    size = _check_grid(record)
    rows = record.get("observations")
    if not isinstance(rows, list) or not 4 <= len(rows) <= 1024:
        raise ValidationError("Supply 4–1024 conveyor observations")
    groups, seen = defaultdict(list), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValidationError("Conveyor observations must be objects")
        name, pass_id = row.get("id"), row.get("pass_id")
        count, role = row.get("encoder_count"), row.get("role")
        center = np.asarray(row.get("center"), dtype=float)
        if not valid_timing_label(name) or name in seen or not valid_timing_label(pass_id):
            raise ValidationError("Supply unique observation IDs and a pass ID for each target")
        if type(count) is not int or abs(count) > 2**63 - 1 or role not in ("train", "held_out"):
            raise ValidationError("Use unwrapped integer counts and train or held_out roles")
        if center.shape != (2,) or not np.all((0 <= center) & (center <= np.asarray(size) - 1)):
            raise ValidationError("Each taught center must be in the calibration image")
        seen.add(name)
        groups[pass_id].append(row)
    return size, groups


def _centered_pass(name, rows):
    training = [row for row in rows if row["role"] == "train"]
    checks = [row for row in rows if row["role"] == "held_out"]
    if len(training) < 3 or not checks:
        raise ValidationError(f"Pass {name} requires three training views and a held-out view")
    low = min(row["encoder_count"] for row in training)
    high = max(row["encoder_count"] for row in training)
    if any(not low <= row["encoder_count"] <= high for row in checks):
        raise ValidationError(f"Held-out views in pass {name} must be inside its teaching interval")
    # Remove the potentially large counter origin in integers before converting to float.
    counts = np.asarray([row["encoder_count"] - low for row in training], dtype=float)
    centers = np.asarray([row["center"] for row in training], dtype=float)
    mean_count = float(counts.mean())
    mean_center = centers.mean(axis=0)
    dx = counts - mean_count
    return {
        "anchor": low,
        "span": high - low,
        "mean_count": mean_count,
        "mean_center": mean_center,
        "numerator": dx @ (centers - mean_center),
        "denominator": float(dx @ dx),
    }


class CalibrateConveyorMotion(Block):
    type_id, title = "calibration.teach_conveyor_motion", "Teach conveyor motion"
    category, block_type, subtype = "Calibration", "Input", "Robot coordinates"
    description = "Fit pixels per count from taught target positions and check held-out views."
    inputs = (Port("observations", "data", required=False, required_when_connected=True),)
    outputs = (Port("motion", "data", required=False), Port("report", "data"))
    defaults = {"path": "", "min_training_travel_pixels": 10.0, "max_residual_pixels": 0.75}
    parameter_ranges = {
        "min_training_travel_pixels": NumericRange(0.001, 100_000),
        "max_residual_pixels": NumericRange(0.001, 100_000),
    }
    parameter_help = {
        "path": "Optional project-relative conveyor_motion_observations_v1 JSON file.",
        "min_training_travel_pixels": "Minimum fitted travel in each target pass.",
        "max_residual_pixels": "Maximum Euclidean error at any training or held-out observation.",
    }
    output_help = {
        "motion": "Approved signed vector in pixels per count, bound to the taught image grid.",
        "report": "Per-pass coverage and residuals for the training and held-out observations.",
    }
    project_path_parameters = ("path",)
    process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("Enter a conveyor teaching JSON path", "path")

    def process(self, inputs):
        p = self.parameters
        data = inputs.get("observations")
        if p["path"]:
            if "observations" in inputs:
                raise ValidationError("Supply one observation input or one teaching file")
            data = recorded_json(p["path"], self.project_dir)
        size, groups = _observations(data)
        stats = {name: _centered_pass(name, rows) for name, rows in groups.items()}
        report = {
            "model": "conveyor_motion_calibration_report_v1",
            "run_id": data["run_id"],
            "image_size": size,
            "max_allowed_residual_pixels": p["max_residual_pixels"],
        }
        if any(row["span"] == 0 for row in stats.values()):
            reason = "conveyor_calibration_no_encoder_span"
            report.update(status="withheld", failed_gates=[reason])
            return Result(
                {"motion": NO_VALUE, "report": report},
                passed=False,
                fail_reasons=[reason],
                message="Each target pass needs encoder travel",
            )
        vector = sum(row["numerator"] for row in stats.values()) / sum(
            row["denominator"] for row in stats.values()
        )
        scale = float(np.hypot(*vector))
        passes = [
            {
                "pass_id": name,
                "encoder_span": row["span"],
                "fitted_travel_pixels": row["span"] * scale,
            }
            for name, row in stats.items()
        ]
        samples = []
        for row in data["observations"]:
            fitted = stats[row["pass_id"]]
            delta = (row["encoder_count"] - fitted["anchor"]) - fitted["mean_count"]
            center = fitted["mean_center"] + delta * vector
            residual = np.asarray(row["center"], float) - center
            samples.append(
                {
                    "id": row["id"],
                    "pass_id": row["pass_id"],
                    "role": row["role"],
                    "encoder_count": row["encoder_count"],
                    "center": row["center"],
                    "fitted_center": center.tolist(),
                    "error_pixels": float(np.hypot(*residual)),
                }
            )
        failed = []
        if min(row["fitted_travel_pixels"] for row in passes) < p["min_training_travel_pixels"]:
            failed.append("conveyor_calibration_insufficient_travel")
        for role in ("train", "held_out"):
            errors = [row["error_pixels"] for row in samples if row["role"] == role]
            peak = max(errors)
            report[role] = {
                "count": len(errors),
                "maximum_error_pixels": peak,
                "rms_error_pixels": float(np.sqrt(np.mean(np.square(errors)))),
            }
            if peak > p["max_residual_pixels"]:
                failed.append(f"conveyor_calibration_{role}_residual")
        report.update(
            status="withheld" if failed else "accepted",
            pixels_per_count=vector.tolist(),
            passes=passes,
            samples=samples,
            failed_gates=failed,
        )
        motion = NO_VALUE
        if not failed:
            motion = {
                "model": "conveyor_motion_v1",
                "run_id": data["run_id"],
                "image_size": size,
                "pixels_per_count": vector.tolist(),
            }
            if "spatial" in data:
                motion["spatial"] = data["spatial"]
            conveyor_motion_vector(motion)
        graphics = {}
        if self.capture_graphics:
            values = np.column_stack(
                (
                    [row["error_pixels"] for row in samples],
                    np.full(len(samples), p["max_residual_pixels"]),
                )
            )
            chart = profile_plot(
                values,
                np.ones(len(samples), dtype=bool),
                ("Residual", "Limit"),
                "observation index",
                "error (px)",
            )
            review_label(
                chart,
                "Withheld" if failed else "Accepted",
                (440, 289),
                REJECTED if failed else ACCEPTED,
            )
            graphics["Conveyor teaching residuals"] = chart
        return Result(
            {"motion": motion, "report": report},
            passed=not failed,
            fail_reasons=failed,
            graphics=graphics,
            message=f"Motion {vector[0]:+.4g}, {vector[1]:+.4g} px/count",
        )
