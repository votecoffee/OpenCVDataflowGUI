"""Resolve a continuous encoder count at an image capture timestamp."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .capture_timing import capture_clock_query, recorded_json
from .clock_alignment import valid_clock_stamp
from .core import Block, Port, Result
from .hand_eye_timing_file import valid_timing_label
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE

_MAX_COUNT = 2**63 - 1
_NS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class EncoderTrack:
    clock: str
    modulus: int
    timestamps: tuple
    counts: tuple
    raw_counts: tuple


def _track(data, maximum_rate):
    if not isinstance(data, dict) or data.get("model") != "encoder_track_v1":
        raise ValidationError("Supply an encoder_track_v1 record")
    clock, samples = data.get("clock"), data.get("samples")
    modulus = data.get("counter_modulus", 0)
    if (
        not valid_timing_label(clock)
        or not isinstance(samples, list)
        or not 1 <= len(samples) <= 20_000
    ):
        raise ValidationError("Declare the encoder clock and 1–20,000 samples")
    if type(modulus) is not int or modulus == 1 or not 0 <= modulus <= 2**53:
        raise ValidationError("Encoder counter modulus must be zero or an integer from 2 to 2^53")
    timestamps, raw_counts, counts = [], [], []
    rate = Fraction(str(maximum_rate))
    for row in samples:
        if not isinstance(row, dict):
            raise ValidationError("Use one object per encoder sample")
        stamp, raw = row.get("timestamp_ns"), row.get("count")
        if not valid_clock_stamp(stamp) or (timestamps and stamp <= timestamps[-1]):
            raise ValidationError("Encoder timestamps must increase in integer nanoseconds")
        if type(raw) is not int or abs(raw) > _MAX_COUNT or (modulus and not 0 <= raw < modulus):
            raise ValidationError("Encoder sample count is outside its declared counter range")
        if counts:
            allowed = Fraction(stamp - timestamps[-1], _NS_PER_SECOND) * rate
            delta = raw - raw_counts[-1]
            if modulus:
                if 2 * allowed >= modulus:
                    raise ValidationError("Encoder sampling is too sparse to resolve rollover")
                delta %= modulus
                if 2 * delta > modulus:
                    delta -= modulus
            if abs(delta) > allowed:
                raise ValidationError(
                    "Encoder count changed faster than the configured maximum rate"
                )
            unwrapped = counts[-1] + delta
        else:
            unwrapped = raw
        if abs(unwrapped) > _MAX_COUNT:
            raise ValidationError("Unwrapped encoder count exceeds the supported integer range")
        timestamps.append(stamp)
        raw_counts.append(raw)
        counts.append(unwrapped)
    return EncoderTrack(clock, modulus, tuple(timestamps), tuple(counts), tuple(raw_counts))


class EncoderAtCaptureTime(Block):
    type_id, title = "calibration.encoder_at_capture_time", "Encoder at capture time"
    category, block_type = "Calibration", "Input"
    subtype = "Robot coordinates"
    description = "Resolve an unwrapped encoder position on the recorded exposure timestamp."
    inputs = (
        Port("capture", "any"),
        Port("track", "data", required=False, required_when_connected=True),
        Port("clock_alignment", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("encoder", "integer", required=False),
        Port("accepted_capture", "any", required=False),
        Port("report", "data"),
    )
    defaults = {"path": "", "maximum_gap_ms": 50.0, "maximum_count_rate": 100_000.0}
    parameter_ranges = {
        "maximum_gap_ms": NumericRange(0, 60_000),
        "maximum_count_rate": NumericRange(0.001, 1e12),
    }
    parameter_help = {
        "path": "Optional project-relative encoder_track_v1 JSON file instead of a track input.",
        "maximum_gap_ms": "Inclusive bracket limit. Zero accepts exact samples only.",
        "maximum_count_rate": "Physical bound in counts per second, used to qualify rollover.",
    }
    input_help = {
        "capture": "Timestamped image/depth, or data with clock and integer timestamp_ns.",
        "track": "Recorded encoder counts and their sample timestamps.",
        "clock_alignment": "Optional conversion from the capture clock to the encoder clock.",
    }
    output_help = {
        "encoder": "Unwrapped encoder count rounded to the nearest integer.",
        "accepted_capture": "Original capture and ticket, emitted with the encoder count.",
        "report": "Raw and unwrapped bracket counts, timestamps and lookup status.",
    }
    project_path_parameters = ("path",)
    payload_reference = "capture"
    process_inputs_readonly = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def reset_runtime(self):
        self._track_cache = None

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("Enter an encoder track JSON path", "path")

    def _resolve_track(self, inputs):
        p = self.parameters
        if not p["path"]:
            return _track(inputs.get("track"), p["maximum_count_rate"])
        if "track" in inputs:
            raise ValidationError("Supply one encoder track or one track file")
        path = Path(p["path"])
        if not path.is_absolute():
            if self.project_dir is None:
                raise ValidationError("Save or open the project before using a relative track path")
            path = self.project_dir / path
        stat = path.stat()
        signature = (path, stat.st_mtime_ns, stat.st_size, p["maximum_count_rate"])
        if self._track_cache is None or self._track_cache[0] != signature:
            self._track_cache = (
                signature,
                _track(recorded_json(path, self.project_dir), p["maximum_count_rate"]),
            )
        return self._track_cache[1]

    def _hold(self, report, code, message):
        return Result(
            {
                "encoder": NO_VALUE,
                "accepted_capture": NO_VALUE,
                "report": {**report, "status": code},
            },
            passed=False,
            fail_reasons=[{"code": code, "message": message}],
            message=message,
        )

    def process(self, inputs):
        track = self._resolve_track(inputs)
        stamp, timing, problem = capture_clock_query(
            inputs["capture"],
            self.input_payloads["capture"],
            track.clock,
            inputs.get("clock_alignment", NO_VALUE),
        )
        report = {
            "model": "encoder_at_capture_time_v1",
            "encoder_clock": track.clock,
            "counter_modulus": track.modulus,
            **timing,
        }
        if problem:
            code, message = problem
            return self._hold(report, f"encoder_{code}", message)
        report["query_timestamp_ns"] = stamp
        index = bisect_left(track.timestamps, stamp)
        if index < len(track.timestamps) and track.timestamps[index] == stamp:
            before = after = index
        elif index == 0 or index == len(track.timestamps):
            return self._hold(
                report, "encoder_outside_track", "Capture query time is outside the encoder track"
            )
        else:
            before, after = index - 1, index
        first, last = track.timestamps[before], track.timestamps[after]
        gap = last - first
        count_before, count_after = track.counts[before], track.counts[after]
        report.update(
            before_ns=first,
            after_ns=last,
            gap_ns=gap,
            raw_before=track.raw_counts[before],
            raw_after=track.raw_counts[after],
            count_before=count_before,
            count_after=count_after,
        )
        if gap > round(self.parameters["maximum_gap_ms"] * 1e6):
            return self._hold(
                report, "encoder_bracket_too_wide", "Encoder bracket exceeds the allowed gap"
            )
        count = count_before
        if gap:
            position = count_before + Fraction((count_after - count_before) * (stamp - first), gap)
            count = round(position)
        report.update(status="interpolated" if gap else "exact", encoder=count)
        return Result(
            {"encoder": count, "accepted_capture": inputs["capture"], "report": report},
            message=f"Encoder count {count} at capture time",
        )
