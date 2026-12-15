"""Recorded capture stamps shared by image replay and timestamp-qualified lookups."""

import json
from pathlib import Path

from .clock_alignment import map_clock_stamp, valid_clock_stamp, validate_clock_alignment
from .hand_eye_timing_file import valid_timing_label
from .parameter_validation import ValidationError
from .payloads import NO_VALUE


def recorded_json(path, project_dir):
    path = Path(path)
    if not path.is_absolute():
        if project_dir is None:
            raise ValidationError("Save or open the project before using a relative recording path")
        path = project_dir / path
    limit = 2 * 1024 * 1024
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValidationError("Recorded timing JSON exceeds 2 MiB")
    return json.loads(raw)


def image_capture_times(data, files):
    if not isinstance(data, dict) or data.get("schema") != "image_capture_timestamps_v1":
        raise ValidationError("Choose an image_capture_timestamps_v1 recording")
    clock, rows = data.get("clock"), data.get("frames")
    if not valid_timing_label(clock) or not isinstance(rows, list) or not 1 <= len(rows) <= 20_000:
        raise ValidationError("Declare a clock and 1–20,000 image capture timestamps")
    by_name = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValidationError("Image capture timestamps must be frame records")
        name, stamp = row.get("filename"), row.get("timestamp_ns")
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 255
            or any(c in name for c in ("/", "\\", "\0"))
            or name in by_name
            or not valid_clock_stamp(stamp)
        ):
            raise ValidationError("Use unique filenames with integer capture stamps")
        by_name[name] = {"clock": clock, "timestamp_ns": stamp}
    names = [path.name for path in files]
    if len(set(names)) != len(names):
        raise ValidationError(
            "The selected image files must have unique basenames for timing replay"
        )
    missing = next((name for name in names if name not in by_name), None)
    if missing is not None:
        raise ValidationError(f"No recorded capture timestamp for {missing}")
    return {name: by_name[name] for name in names}


def capture_clock_query(value, payload, target_clock, alignment=NO_VALUE):
    """Return a lookup stamp, a timing report fragment and an optional hold reason."""
    capture = payload.get("capture_time", payload.get("recorded_rgbd", value))
    capture = capture if isinstance(capture, dict) else {}
    clock, stamp = capture.get("clock"), capture.get("timestamp_ns")
    if not valid_timing_label(clock) or not valid_clock_stamp(stamp):
        return None, {}, ("timestamp_missing", "Capture lacks a clock and integer timestamp")
    report = {"capture_clock": clock, "capture_timestamp_ns": stamp}
    if alignment is NO_VALUE:
        if clock != target_clock:
            return None, report, ("clock_mismatch", "Capture and samples declare different clocks")
        return stamp, report, None
    validate_clock_alignment(alignment)
    report["clock_alignment_run_id"] = alignment["run_id"]
    if clock != alignment["source_clock"] or target_clock != alignment["target_clock"]:
        return (
            None,
            report,
            (
                "clock_alignment_mismatch",
                "Alignment must map the capture clock to the sample clock",
            ),
        )
    if not alignment["first_source_ns"] <= stamp <= alignment["last_source_ns"]:
        return (
            None,
            report,
            (
                "clock_alignment_outside_interval",
                "Capture stamp is outside the calibrated clock interval",
            ),
        )
    stamp = map_clock_stamp(alignment, stamp)
    report["aligned_timestamp_ns"] = stamp
    return stamp, report, None
