"""Align two recorded clocks from explicitly paired events."""

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from .core import Block, Port, Result
from .hand_eye_timing_file import valid_timing_label
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .projection import profile_plot
from .result_graphics import ACCEPTED, REJECTED, review_label

_PPT = 10**12
_PPT_PER_PPM = 10**6
_MAX_DRIFT_PPM = 10_000
_MODEL = "clock_alignment_v1"


def valid_clock_stamp(value):
    return type(value) is int and 0 <= value < 2**63


def _clock_names(record):
    names = tuple(record.get(key) for key in ("source_clock", "target_clock", "run_id"))
    if not all(valid_timing_label(name) for name in names) or names[0] == names[1]:
        raise ValidationError("Declare two distinct clocks and a calibration run ID")
    return names


def map_clock_stamp(alignment, stamp):
    """Map an integer timestamp using the anchored, fixed-point rate."""
    delta = stamp - alignment["source_anchor_ns"]
    adjustment = round(Fraction(delta * alignment["rate_adjustment_ppt"], _PPT))
    return alignment["target_anchor_ns"] + delta + adjustment


def validate_clock_alignment(value):
    if not isinstance(value, dict) or value.get("model") != _MODEL:
        raise ValidationError("Supply an approved clock_alignment_v1 record", "clock_alignment")
    _clock_names(value)
    start, end, source, target = (
        value.get(key)
        for key in ("first_source_ns", "last_source_ns", "source_anchor_ns", "target_anchor_ns")
    )
    drift = value.get("rate_adjustment_ppt")
    if (
        not all(valid_clock_stamp(ns) for ns in (start, end, source, target))
        or not start < end
        or not start <= source <= end
        or type(drift) is not int
        or abs(drift) > _MAX_DRIFT_PPM * _PPT_PER_PPM
        or not all(valid_clock_stamp(map_clock_stamp(value, stamp)) for stamp in (start, end))
    ):
        raise ValidationError("Invalid clock alignment interval, anchor or rate", "clock_alignment")


def _paired_events(data):
    if not isinstance(data, dict) or data.get("schema") != "clock_trigger_pairs_v1":
        raise ValidationError("Expected clock_trigger_pairs_v1 matched trigger events")
    _clock_names(data)
    pairs = data.get("pairs")
    if not isinstance(pairs, list) or not 5 <= len(pairs) <= 1024:
        raise ValidationError("Provide 5–1024 matched trigger events")
    seen = set()
    train, heldout = [], []
    previous_source = previous_target = -1
    for row in pairs:
        if not isinstance(row, dict):
            raise ValidationError("Use one object per trigger event")
        event_id = row.get("id")
        if not valid_timing_label(event_id) or event_id in seen:
            raise ValidationError("Give each paired trigger a unique event ID")
        seen.add(event_id)
        source, target = row.get("source_ns"), row.get("target_ns")
        if (
            not valid_clock_stamp(source)
            or not valid_clock_stamp(target)
            or source <= previous_source
            or target <= previous_target
        ):
            raise ValidationError("Both clocks must have strictly increasing integer ns stamps")
        previous_source, previous_target = source, target
        role = row.get("role")
        if role not in ("train", "held_out"):
            raise ValidationError("Assign every event to train or held_out")
        (train if role == "train" else heldout).append(row)
    if len(train) < 3 or len(heldout) < 2:
        raise ValidationError("Provide at least three training and two held-out trigger pairs")
    start, end = train[0]["source_ns"], train[-1]["source_ns"]
    if heldout[0]["source_ns"] < start or heldout[-1]["source_ns"] > end:
        raise ValidationError("Held-out triggers must fall inside the training interval")
    return train


def _fit_alignment(data, train):
    source_clock, target_clock, run_id = _clock_names(data)
    start, end = train[0]["source_ns"], train[-1]["source_ns"]
    target = train[0]["target_ns"]
    x = [row["source_ns"] - start for row in train]
    # Regress only the clock differences. Absolute epochs never enter a float.
    y = [(row["target_ns"] - target) - dx for row, dx in zip(train, x, strict=True)]
    count = len(train)
    sx, sy = sum(x), sum(y)
    skew = Fraction(
        count * sum(a * b for a, b in zip(x, y, strict=True)) - sx * sy,
        count * sum(a * a for a in x) - sx * sx,
    )
    intercept = (sy - skew * sx) / count
    # Anchor at the middle training event to limit rounding error in both directions.
    middle = x[count // 2]
    return {
        "model": _MODEL,
        "source_clock": source_clock,
        "target_clock": target_clock,
        "run_id": run_id,
        "source_anchor_ns": start + middle,
        "target_anchor_ns": target + middle + round(intercept + middle * skew),
        "rate_adjustment_ppt": round(skew * _PPT),
        "first_source_ns": start,
        "last_source_ns": end,
    }


def _errors(samples, role):
    residuals = [row["residual_ns"] for row in samples if row["role"] == role]
    return {
        "sample_count": len(residuals),
        "rms_error_ns": math.sqrt(sum(error * error for error in residuals) / len(residuals)),
        "max_error_ns": max(abs(error) for error in residuals),
    }


class CalibrateClockAlignment(Block):
    type_id, title = "calibration.align_clocks", "Align clocks from paired triggers"
    category = block_type = "Calibration"
    subtype = "Robot coordinates"
    description = "Fit clock offset and rate from matched trigger events and check held-out pairs."
    inputs = (Port("pairs", "data", required=False, required_when_connected=True),)
    outputs = (Port("alignment", "data", required=False), Port("report", "data"))
    defaults = {"path": "", "min_span_ms": 1000.0, "max_drift_ppm": 1000.0, "max_error_us": 100.0}
    parameter_ranges = {
        "min_span_ms": NumericRange(0.001, 3.6e6),
        "max_drift_ppm": NumericRange(0.001, _MAX_DRIFT_PPM),
        "max_error_us": NumericRange(0.001, 1e6),
    }
    parameter_help = {
        "path": "Optional project-relative clock_trigger_pairs_v1 JSON instead of a wired input.",
        "min_span_ms": "Minimum source-clock span from the first to last training event.",
        "max_drift_ppm": "Maximum absolute difference in clock rates, in parts per million.",
        "max_error_us": "Maximum absolute residual allowed for any paired event, in microseconds.",
    }
    output_help = {
        "alignment": "Approved affine conversion restricted to the training timestamp interval.",
        "report": "Rate difference, fitted interval, and training and held-out residuals.",
    }
    project_path_parameters = ("path",)
    process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("Enter a JSON path or leave it empty", "path")

    def _read_pairs(self, inputs):
        if not self.parameters["path"]:
            return inputs.get("pairs")
        if "pairs" in inputs:
            raise ValidationError("Supply one paired-event input or one JSON file")
        path = Path(self.parameters["path"])
        if not path.is_absolute():
            if self.project_dir is None:
                raise ValidationError("Save the project before using a relative event path")
            path = self.project_dir / path
        limit = 1024 * 1024
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValidationError("Clock event JSON exceeds 1 MiB")
        return json.loads(raw)

    def process(self, inputs):
        p = self.parameters
        data = self._read_pairs(inputs)
        train = _paired_events(data)
        alignment = _fit_alignment(data, train)
        span_ns = alignment["last_source_ns"] - alignment["first_source_ns"]
        samples = [
            {
                "id": row["id"],
                "role": row["role"],
                "source_ns": row["source_ns"],
                "target_ns": row["target_ns"],
                "residual_ns": map_clock_stamp(alignment, row["source_ns"]) - row["target_ns"],
            }
            for row in data["pairs"]
        ]
        training, heldout = (_errors(samples, role) for role in ("train", "held_out"))
        drift_ppm = alignment["rate_adjustment_ppt"] / _PPT_PER_PPM
        limit_ns = round(p["max_error_us"] * 1000)
        failed = []
        if span_ns < round(p["min_span_ms"] * 1e6):
            failed.append("clock_alignment_short_interval")
        if abs(drift_ppm) > p["max_drift_ppm"]:
            failed.append("clock_alignment_rate_limit")
        if training["max_error_ns"] > limit_ns:
            failed.append("clock_alignment_training_residual")
        if heldout["max_error_ns"] > limit_ns:
            failed.append("clock_alignment_heldout_residual")
        passed = not failed
        if passed:
            validate_clock_alignment(alignment)
        report = {
            "model": "clock_alignment_report_v1",
            "status": "accepted" if passed else "withheld",
            "run_id": alignment["run_id"],
            "source_clock": alignment["source_clock"],
            "target_clock": alignment["target_clock"],
            "drift_ppm": drift_ppm,
            "source_span_ns": span_ns,
            "max_allowed_error_ns": limit_ns,
            "training": training,
            "heldout": heldout,
            "samples": samples,
            "failed_gates": failed,
        }
        graphics = {}
        if self.capture_graphics:
            residual_us = np.asarray([abs(row["residual_ns"]) / 1000 for row in samples])
            values = np.column_stack((residual_us, np.full(len(samples), limit_ns / 1000)))
            chart = profile_plot(
                values,
                np.ones(len(samples), dtype=bool),
                ("Residual", "Limit"),
                "trigger index",
                "absolute error (us)",
            )
            review_label(
                chart,
                "Accepted" if passed else "Withheld",
                (440, 289),
                ACCEPTED if passed else REJECTED,
            )
            graphics["Clock alignment residuals"] = chart
        return Result(
            {"alignment": alignment if passed else NO_VALUE, "report": report},
            passed=passed,
            fail_reasons=failed,
            graphics=graphics,
            message=f"{drift_ppm:+.3f} ppm, held-out maximum {heldout['max_error_ns'] / 1000:g} us",
        )
