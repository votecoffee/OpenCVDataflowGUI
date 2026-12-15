"""Check predicted conveyor arrivals against independently paired measurements."""

import hashlib
import json
from collections import Counter
from copy import deepcopy

from .capture_timing import recorded_json
from .conveyor_tracking import encoder_count
from .core import Block, Port, Result
from .hand_eye_timing_file import valid_timing_label
from .outcomes import failed_input
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, check_spatial
from .tickets import ticket_key


def _capture_key(ticket):
    _, kind, value = ticket_key(ticket)
    session = ticket["session"]
    filename_ticket = kind == "string" and session.endswith(f":file:{ticket['sequence']}")
    if session != "external" and not filename_ticket:
        raise ValueError("Use a filename ticket or an externally assigned camera ticket")
    return ticket["source"], kind, value


def _witness_index(data):
    if not isinstance(data, dict) or data.get("schema") != "conveyor_crossing_witness_v1":
        raise ValidationError("Supply a conveyor_crossing_witness_v1 recording")
    rows = data.get("witnesses")
    if (
        not valid_timing_label(data.get("run_id"))
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= 4096
    ):
        raise ValidationError("Declare a run ID and 1–4096 witness records")

    indexed, ids = {}, set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValidationError("Each witness must be a record")
        identifier = row.get("id")
        count = encoder_count(row.get("encoder_count"))
        if (
            not valid_timing_label(identifier)
            or identifier in ids
            or type(count) is not int
            or row.get("direction") not in ("positive_to_negative", "negative_to_positive")
        ):
            raise ValidationError("Use unique witness IDs, whole encoder counts and a direction")
        ticket = row.get("capture")
        if not isinstance(ticket, dict) or not valid_timing_label(ticket.get("source")):
            raise ValidationError("Each witness needs the external camera source, kind and value")
        key = _capture_key(
            {
                **ticket,
                "model": "flow_ticket_v1",
                "session": "external",
                "sequence": 1,
            }
        )
        if key in indexed:
            raise ValidationError("Supply only one independently paired witness per camera capture")
        ids.add(identifier)
        indexed[key] = row
    return indexed


def witness_digest(witness):
    """Bind emitted reports to the exact witness data they evaluated."""
    canonical = json.dumps(witness, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class VerifyConveyorCrossings(Block):
    type_id, title = "inspection.verify_conveyor_crossings", "Verify conveyor crossings"
    category = block_type = "Inspection"
    subtype = "Conveyor"
    description = "Compare predicted arrivals with paired, independently latched encoder counts."
    inputs = (
        Port("crossings", "data"),
        Port("witnesses", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("verified", "data", required=False), Port("report", "data"))
    defaults = {"path": "", "maximum_error_counts": 2}
    parameter_ranges = {"maximum_error_counts": NumericRange(0, whole=True)}
    parameter_help = {
        "path": "Project-relative witness JSON file. Leave empty when wiring Witnesses.",
        "maximum_error_counts": "Largest allowed absolute error in unwrapped encoder counts.",
    }
    input_help = {
        "crossings": "Estimated crossings or corrected arrivals from Apply conveyor offset.",
        "witnesses": "Independent sensor readings paired to filename or external camera tickets.",
    }
    output_help = {
        "verified": "Crossings and witness counts when every estimate passes.",
        "report": "Signed errors, missing or ambiguous pairings and reasons for a withheld batch.",
    }
    project_path_parameters = ("path",)
    requires_serial_execution = sequence_memory = process_inputs_readonly = True
    payload_reference = "crossings"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def reset_runtime(self):
        self._witness_run = None
        self._used = set()

    def copy_runtime_from(self, other):
        self._witness_run = other._witness_run
        self._used = other._used.copy()

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("Enter a witness recording path or leave it empty", "path")

    @staticmethod
    def _result(crossings, report, reason=None):
        rows = report["rows"]
        reasons = sorted({row["reason"] for row in rows if row["reason"]})
        if reason:
            reasons.append(reason)
        report["status"] = "held" if reasons else "verified"
        report["failed_checks"] = reasons
        checked = sum(not row["reason"] for row in rows)
        report["verified_count"] = checked
        verified = (
            NO_VALUE
            if reasons
            else {
                **deepcopy(crossings),
                "witness_run_id": report["run_id"],
                "items": [
                    {
                        **deepcopy(event),
                        "witness_id": row["witness_id"],
                        "witness_encoder_count": row["witness_encoder_count"],
                        "error_counts": row["error_counts"],
                    }
                    for event, row in zip(crossings["items"], rows, strict=True)
                ],
            }
        )
        return Result(
            {"verified": verified, "report": report},
            passed=not reasons,
            fail_reasons=reasons,
            message=f"{checked}/{crossings['count']} crossing estimates verified",
        )

    def process(self, inputs):
        p = self.parameters
        crossings = inputs["crossings"]
        if not isinstance(crossings, dict) or crossings.get("model") not in (
            "conveyor_crossings_v1",
            "conveyor_arrivals_v1",
        ):
            raise ValidationError(
                "Connect Conveyor inspection line or Apply conveyor offset", "crossings"
            )
        corrected = crossings["model"] == "conveyor_arrivals_v1"
        qualification = crossings.get("qualification")
        offset = (
            encoder_count(qualification.get("offset_counts"))
            if isinstance(qualification, dict)
            else None
        )
        items = crossings.get("items")
        if (
            not isinstance(items, list)
            or not 1 <= len(items) <= 128
            or crossings.get("count") != len(items)
            or any(not isinstance(item, dict) for item in items)
        ):
            raise ValidationError("Use a nonempty crossing batch from Conveyor inspection line")
        witness = inputs.get("witnesses")
        if p["path"]:
            if "witnesses" in inputs:
                raise ValidationError("Choose one witness input or witness file")
            witness = recorded_json(p["path"], self.project_dir)
        index = _witness_index(witness)
        size = crossings.get("image_size")
        payload = self.input_payloads["crossings"]
        spatial = payload.get("spatial")
        maximum = p["maximum_error_counts"]
        report = {
            "model": "conveyor_crossing_verification_v1",
            "run_id": witness["run_id"],
            "witness_sha256": witness_digest(witness),
            "crossings_source": payload.get("outcome", {}).get("source", {}).get("id"),
            "estimate_basis": "corrected_arrival" if corrected else "crossing",
            "image_size": size,
            "line": deepcopy(crossings.get("line")),
            "crossing_count": len(items),
            "maximum_error_counts": maximum,
            "rows": [],
        }
        if (
            not isinstance(witness.get("spatial"), dict)
            or not witness["spatial"].get("root_id")
            or witness["spatial"] != spatial
            or crossings.get("line") is None
            or witness.get("line") != crossings["line"]
        ):
            return self._result(crossings, report, "conveyor_witness_line_or_frame_mismatch")
        check_spatial({"spatial": spatial}, size)
        if corrected and (type(offset) is not int or failed_input(ValuePacket(crossings, payload))):
            return self._result(crossings, report, "conveyor_witness_invalid_arrival_correction")

        keys = []
        for event in items:
            try:
                keys.append(_capture_key(event.get("source_capture_after")))
            except ValueError:
                keys.append(None)
        occurrences = Counter(keys)
        if witness["run_id"] != self._witness_run:
            self.reset_runtime()
            self._witness_run = witness["run_id"]
        encountered = set(keys).intersection(index)
        if len(self._used | encountered) > 4096:
            return self._result(crossings, report, "conveyor_witness_history_full")
        for event, key in zip(items, keys, strict=True):
            reading = index.get(key)
            original = encoder_count(event.get("crossing_encoder_count"))
            estimate = encoder_count(event.get("arrival_encoder_count")) if corrected else original
            row = {
                "track_id": event.get("track_id"),
                "capture": deepcopy(event.get("source_capture_after")),
                "predicted_encoder_count": estimate,
                "reason": None,
            }
            if corrected:
                row["crossing_encoder_count"] = original
            if key is None or reading is None:
                row["reason"] = "conveyor_witness_missing_pair"
            elif occurrences[key] > 1:
                row["reason"] = "conveyor_witness_ambiguous_pair"
            elif key in self._used:
                row["reason"] = "conveyor_witness_pair_already_used"
            elif type(estimate) is not int or type(original) is not int:
                row["reason"] = "conveyor_witness_invalid_estimate"
            elif corrected and estimate - original != offset:
                row["reason"] = "conveyor_witness_invalid_arrival_correction"
            else:
                error = reading["encoder_count"] - estimate
                row.update(
                    witness_id=reading["id"],
                    witness_encoder_count=reading["encoder_count"],
                    error_counts=error,
                )
                if corrected:
                    row["uncorrected_error_counts"] = reading["encoder_count"] - original
                if reading["direction"] != event.get("direction"):
                    row["reason"] = "conveyor_witness_direction_mismatch"
                elif abs(error) > maximum:
                    row["reason"] = "conveyor_witness_error_exceeded"
            report["rows"].append(row)
        self._used.update(encountered)
        return self._result(crossings, report)
