"""Publish and select a reviewed timing correction independently of calibration replay."""

import hashlib
import json
from pathlib import Path

from .calibration_revisions import check_sha256
from .core import Block, Port, Result
from .geometry_fileio import exclusive_output
from .parameter_validation import NumericRange, ValidationError

TIMING_CONVENTION = "robot_query_time=image_acquisition_time+offset"
OFFSET_RANGE = NumericRange(-10_000, 10_000)
_MODEL = "saved_hand_eye_timing_v1"
_MAX_BYTES = 16 * 1024
_LIMIT_MESSAGE = "Timing correction file exceeds 16 KiB"


def valid_timing_label(value):
    return isinstance(value, str) and 1 <= len(value) <= 128 and value.strip() == value


def timing_offset(record):
    if (
        not isinstance(record, dict)
        or record.get("model") != "pose_time_correction_v1"
        or not valid_timing_label(record.get("clock"))
        or not valid_timing_label(record.get("run_id"))
        or type(record.get("offset_ms")) not in (int, float)
    ):
        raise ValidationError("Supply an approved pose_time_correction_v1", "correction")
    return OFFSET_RANGE.check(record["offset_ms"], "Timing correction", "correction")


def _heldout_evidence(value):
    if not isinstance(value, dict):
        raise ValidationError("Supply a held-out timing qualification", "report")
    count = value.get("sample_count")
    if type(count) is not int or not 1 <= count <= 64:
        raise ValidationError("A timing qualification requires 1–64 held-out views", "report")
    evidence = {"sample_count": count}
    for key, maximum in (("translation_rms_mm", 100), ("rotation_rms_degrees", 30)):
        metric = value.get(key)
        if type(metric) not in (int, float):
            raise ValidationError(f"Missing held-out metric {key}", "report")
        evidence[key] = NumericRange(0, maximum).check(metric, key, "report")
    return evidence


def _unique_fields(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"Duplicate timing field {key}")
        record[key] = value
    return record


def _canonical_correction(value):
    timing_offset(value)
    return {key: value[key] for key in ("model", "clock", "run_id", "offset_ms")}


def _info(artifact, digest):
    return {
        "sha256": digest,
        "clock": artifact["correction"]["clock"],
        "run_id": artifact["correction"]["run_id"],
        "offset_ms": artifact["correction"]["offset_ms"],
        "heldout": artifact["heldout"],
    }


class TimingCorrectionFile(Block):
    category, subtype = "Calibration", "Robot coordinates"

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("Enter a timing correction JSON path", "path")

    def _path(self):
        value = self.parameters["path"]
        path = Path(value)
        if not value.strip() or path.suffix.lower() != ".json":
            raise ValidationError("Choose a timing correction JSON file", "path")
        if not path.is_absolute():
            if self.project_dir is None:
                raise ValidationError("Save the project before using a relative path", "path")
            path = self.project_dir / path
        return path


class SaveTimingCorrection(TimingCorrectionFile):
    type_id, title = "output.hand_eye_timing", "Save approved hand–eye timing"
    block_type = "Output"
    description = "Publish an approved offset and held-out evidence to a new JSON file."
    inputs = (Port("correction", "data"), Port("report", "data"))
    outputs = (Port("info", "data"),)
    defaults = {"path": "hand_eye_timing.json"}
    parameter_help = {"path": "New file relative to the project. Existing files are preserved."}
    input_help = {
        "correction": "Approved correction output from Calibrate hand–eye timing from motion.",
        "report": "Matching report output from the same timing fit.",
    }
    preview_safe = False

    def process(self, inputs):
        correction = _canonical_correction(inputs["correction"])
        report = inputs["report"]
        if (
            not isinstance(report, dict)
            or report.get("model") != "hand_eye_time_offset_report_v1"
            or report.get("status") != "accepted"
            or report.get("failed_gates") != []
            or type(report.get("held_out_views_used_in_fit")) is not int
            or report["held_out_views_used_in_fit"] != 0
            or report.get("convention") != TIMING_CONVENTION
            or report.get("run_id") != correction["run_id"]
            or report.get("clock_domain") != correction["clock"]
            or type(report.get("offset_ms")) not in (int, float)
            or report["offset_ms"] != correction["offset_ms"]
        ):
            raise ValidationError("Connect the accepted report from the same timing fit", "report")
        artifact = {
            "model": _MODEL,
            "convention": TIMING_CONVENTION,
            "correction": correction,
            "heldout": _heldout_evidence(report.get("heldout")),
        }
        raw = (json.dumps(artifact, indent=2, allow_nan=False) + "\n").encode("utf-8")
        path = self._path()
        with exclusive_output(path, ".hand-eye-timing-", _MAX_BYTES, _LIMIT_MESSAGE) as stream:
            stream.write(raw)
        return Result(
            {"info": _info(artifact, hashlib.sha256(raw).hexdigest())},
            message=f"Saved timing correction {path.name}",
        )


class LoadTimingCorrection(TimingCorrectionFile):
    type_id, title = "calibration.load_hand_eye_timing", "Load approved hand–eye timing"
    block_type = "Input"
    description = "Load a selected timing correction for replay in another project."
    outputs = (Port("correction", "data"), Port("info", "data"))
    defaults = {"path": "", "expected_sha256": ""}
    project_path_parameters = ("path",)
    parameter_help = {
        "path": "Timing correction JSON relative to the project.",
        "expected_sha256": "Optional exact digest from the save block to pin the approved file.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["expected_sha256"] != "":
            check_sha256(p["expected_sha256"], "expected_sha256")

    def process(self, inputs):
        path = self._path()
        with path.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValidationError(_LIMIT_MESSAGE, "path")
        digest = hashlib.sha256(raw).hexdigest()
        expected = self.parameters["expected_sha256"]
        if expected and digest != expected:
            raise ValidationError("Timing correction file differs from the pinned bytes", "path")
        try:
            artifact = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError) as exc:
            raise ValidationError(f"Invalid timing correction JSON: {exc}", "path") from exc
        if (
            not isinstance(artifact, dict)
            or artifact.get("model") != _MODEL
            or artifact.get("convention") != TIMING_CONVENTION
        ):
            raise ValidationError("Choose a saved hand–eye timing correction", "path")
        correction = _canonical_correction(artifact.get("correction"))
        artifact["heldout"] = _heldout_evidence(artifact.get("heldout"))
        return Result(
            {"correction": correction, "info": _info(artifact, digest)},
            message=f"Loaded timing correction {path.name}",
        )
