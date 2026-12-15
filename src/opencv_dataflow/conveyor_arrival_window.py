"""Classify conveyor arrivals as fresh encoder queries reach their windows."""

from copy import deepcopy

from .conveyor_tracking import encoder_count
from .core import Block, Port, Result
from .outcomes import failed_input
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket
from .tickets import validate_ticket


def _stream(ticket):
    if ticket is None:
        return None
    validated = validate_ticket(ticket)
    return validated["source"], validated["session"]


def _arrival_records(batch):
    if not isinstance(batch, dict) or batch.get("model") != "conveyor_arrivals_v1":
        raise ValidationError("Connect the arrivals output from Apply conveyor offset", "arrivals")
    records = batch.get("items")
    if (
        not isinstance(records, list)
        or not 1 <= len(records) <= 128
        or batch.get("count") != len(records)
    ):
        raise ValidationError("Expected 1 to 128 arrival records", "arrivals")
    seen = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValidationError("Each arrival must be a record", "arrivals")
        name = row.get("track_id")
        target = encoder_count(row.get("arrival_encoder_count"))
        if not isinstance(name, str) or not name or name in seen or type(target) is not int:
            raise ValidationError(
                "Arrivals need unique track IDs and whole encoder counts", "arrivals"
            )
        seen.add(name)
    return records


class ConveyorArrivalWindow(Block):
    type_id, title = "sequence.conveyor_arrival_window", "Conveyor arrival window"
    category = block_type = "Sequence"
    subtype = "Object tracking"
    description = "Track corrected arrivals against fresh readings from the conveyor encoder."
    requires_serial_execution = sequence_memory = process_inputs_readonly = True
    inputs = (
        Port("arrivals", "data", required=False),
        Port("encoder", "number", required=False),
        Port("encoder_report", "data", required=False),
        Port("reset", "boolean", required=False),
    )
    outputs = (Port("due", "data", required=False), Port("report", "data"))
    payload_reference = "encoder"
    flow_primary = ("due",)
    defaults = {
        "encoder_direction": "increasing",
        "lead_counts": 1,
        "lag_counts": 1,
        "maximum_arrivals": 4096,
        "missing_query_hold_count": 0,
    }
    parameter_choices = {"encoder_direction": ("increasing", "decreasing")}
    parameter_ranges = {
        "lead_counts": NumericRange(0, 2**31, whole=True),
        "lag_counts": NumericRange(0, 2**31, whole=True),
        "maximum_arrivals": NumericRange(1, 65_536, whole=True),
        "missing_query_hold_count": NumericRange(0, whole=True),
    }
    parameter_help = {
        "encoder_direction": "Expected encoder count direction during conveyor travel.",
        "lead_counts": "Counts ahead of each estimated arrival that open its window.",
        "lag_counts": "Counts after each estimated arrival that close its window.",
        "maximum_arrivals": "Most unique arrivals remembered until Reset.",
        "missing_query_hold_count": (
            "Hold at this many consecutive missing-query reports until Reset. Zero disables."
        ),
    }
    input_help = {
        "arrivals": "Corrected estimates from Apply conveyor offset.",
        "encoder": "Fresh whole count from the same unwrapped encoder as the crossing estimate.",
        "encoder_report": "Report from the same Recorded encoder queries source as Encoder.",
        "reset": "Clear pending arrivals, history, and encoder faults.",
    }
    output_help = {
        "due": "Arrivals whose windows contain this encoder query, emitted once per track.",
        "report": "Pending, due and missed arrivals, plus encoder faults.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def reset_runtime(self):
        self._pending = {}
        self._seen = {}
        self._encoder = None
        self._stream = None
        self._fault = None
        self._due_total = 0
        self._missed_total = 0
        self._report_source = None
        self._missing_queries = 0

    def copy_runtime_from(self, other):
        self._pending = deepcopy(other._pending)
        self._seen = other._seen.copy()
        self._encoder = other._encoder
        self._stream = other._stream
        self._fault = other._fault
        self._due_total = other._due_total
        self._missed_total = other._missed_total
        self._report_source = other._report_source
        self._missing_queries = other._missing_queries

    def _pending_arrivals(self):
        return [
            {"track_id": row["track_id"], "arrival_encoder_count": row["arrival_encoder_count"]}
            for row in self._pending.values()
        ]

    def _result(self, status, *, due=(), missed=(), reason=None):
        report = {
            "model": "conveyor_arrival_window_report_v1",
            "status": status,
            "encoder_count": self._encoder,
            "pending": self._pending_arrivals(),
            "due": [row["track_id"] for row in due],
            "missed": list(missed),
            "due_total": self._due_total,
            "missed_total": self._missed_total,
        }
        if reason:
            report["reason"] = reason
        if self.parameters["missing_query_hold_count"]:
            report["consecutive_missing_queries"] = self._missing_queries
        value = (
            {
                "model": "conveyor_due_arrivals_v1",
                "encoder_count": self._encoder,
                "count": len(due),
                "items": list(due),
            }
            if due
            else NO_VALUE
        )
        return Result(
            {"due": value, "report": report},
            passed=reason is None,
            fail_reasons=[reason] if reason else [],
            message=(
                f"{len(self._pending)} pending · {len(due)} due · {len(missed)} missed"
                if reason is None
                else reason.replace("_", " ")
            ),
        )

    def _check_query_report(self, inputs, count, ticket):
        if "encoder_report" not in inputs:
            return "encoder_report_missing" if count is not None else None
        report = inputs["encoder_report"]
        payload = self.input_payloads["encoder_report"]
        if failed_input(ValuePacket(report, payload)):
            return "encoder_report_failed"
        if not isinstance(report, dict) or report.get("model") != "encoder_query_replay_report_v1":
            return "encoder_report_invalid"
        source = report.get("encoder_source")
        if not isinstance(source, str) or not source:
            return "encoder_report_invalid"
        if self._report_source is not None and source != self._report_source:
            return "encoder_report_source_changed"

        reported_count = report.get("encoder_count")
        reported_ticket = payload.get("ticket")
        status = report.get("status")
        if status == "reading":
            if (
                count is None
                or type(reported_count) is not int
                or reported_count != count
                or ticket is None
                or ticket != reported_ticket
                or _stream(ticket)[0] != source
            ):
                return "encoder_report_mismatch"
            self._missing_queries = 0
        elif status == "missing_reading":
            if reported_count is not None or count is not None or reported_ticket is not None:
                return "encoder_report_mismatch"
            self._missing_queries += 1
        else:
            return "encoder_report_invalid"
        self._report_source = source
        if self._missing_queries >= self.parameters["missing_query_hold_count"]:
            return "missing_encoder_query_limit"
        return None

    def process(self, inputs):
        if not inputs.get("reset"):
            return self._process_inputs(inputs)
        discarded = self._pending_arrivals()
        reset = {
            "previous_hold_reason": self._fault,
            "previous_encoder_count": self._encoder,
            "discarded_pending_arrivals": len(discarded),
        }
        self.reset_runtime()
        result = self._process_inputs(inputs)
        result.outputs["report"]["reset"] = (
            {**reset, "discarded_arrivals": discarded} if discarded else reset
        )
        result.event_data["reset"] = reset
        return result

    def _process_inputs(self, inputs):
        if self._fault:
            return self._result("held", reason=self._fault)
        for port in ("arrivals", "encoder"):
            if port in inputs and failed_input(
                ValuePacket(inputs[port], self.input_payloads[port])
            ):
                return self._result("held", reason=f"failed_{port}_input")

        count = encoder_count(inputs.get("encoder"))
        if "encoder" in inputs and type(count) is not int:
            raise ValidationError("Enter a whole unwrapped encoder count", "encoder")
        encoder_input = self.input_payloads.get("encoder", {})
        ticket = encoder_input.get("ticket")
        if self.parameters["missing_query_hold_count"]:
            self._fault = self._check_query_report(inputs, count, ticket)
            if self._fault:
                return self._result("held", reason=self._fault)
        batch = inputs.get("arrivals")
        incoming = _arrival_records(batch) if "arrivals" in inputs else []
        provenance = (
            {"qualification": deepcopy(batch["qualification"])}
            if incoming and "qualification" in batch
            else {}
        )
        camera_spatial = self.input_payloads.get("arrivals", {}).get("spatial")
        if camera_spatial is not None:
            provenance["camera_spatial"] = deepcopy(camera_spatial)
        streams = {
            stream
            for stream in (
                self._stream,
                _stream(ticket),
                *(_stream(row.get("query_ticket_after")) for row in incoming),
            )
            if stream is not None
        }
        if len(streams) > 1:
            self._fault = "encoder_stream_changed"
            return self._result("held", reason=self._fault)

        p = self.parameters
        sign = 1 if p["encoder_direction"] == "increasing" else -1
        if count is not None and self._encoder is not None and (count - self._encoder) * sign < 0:
            self._fault = "encoder_reversed"
            return self._result("held", reason=self._fault)

        new = []
        for row in incoming:
            name, target = row["track_id"], int(row["arrival_encoder_count"])
            if name not in self._seen:
                new.append((name, target, row))
            elif target != self._seen[name]:
                return self._result("held", reason="arrival_count_conflict")
        if len(self._seen) + len(new) > p["maximum_arrivals"]:
            return self._result("held", reason="arrival_history_full")

        self._stream = next(iter(streams), None)
        if count is not None:
            self._encoder = count
        lead, lag = int(p["lead_counts"]), int(p["lag_counts"])
        due, missed = [], []
        for name, target, row in new:
            self._seen[name] = target
            if self._encoder is not None and (self._encoder - target) * sign > lag:
                missed.append(
                    {"track_id": name, "arrival_encoder_count": target, "reason": "received_late"}
                )
            else:
                self._pending[name] = {**deepcopy(row), **provenance}
        if count is not None:
            for name, row in tuple(self._pending.items()):
                target = self._seen[name]
                relative = (count - target) * sign
                if relative < -lead:
                    continue
                if relative > lag:
                    missed.append(
                        {
                            "track_id": name,
                            "arrival_encoder_count": target,
                            "reason": "window_skipped",
                        }
                    )
                else:
                    due.append({**row, "window_query_count": count, "window_query_ticket": ticket})
                del self._pending[name]
        due.sort(key=lambda row: (row["arrival_encoder_count"] * sign, row["track_id"]))
        self._due_total += len(due)
        self._missed_total += len(missed)
        status = "monitoring" if count is not None else "waiting_for_encoder"
        return self._result(status, due=due, missed=missed)
