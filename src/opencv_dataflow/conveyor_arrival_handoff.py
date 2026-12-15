"""Emit individual ticketed records from a conveyor arrival window."""

from copy import deepcopy

from .conveyor_tracking import encoder_count
from .core import Block, Port, Result
from .outcomes import failed_input
from .parameter_validation import ValidationError
from .payloads import NO_VALUE, ValuePacket
from .tickets import DIRECT_CLOCK, validate_ticket


class UnpackConveyorArrivals(Block):
    type_id, title = "sequence.unpack_conveyor_arrivals", "Unpack conveyor arrivals"
    category = block_type = "Sequence"
    subtype = "Object tracking"
    description = "Emit one ticketed data record per arrival whose window was reached."
    process_inputs_readonly = True
    inputs = (Port("due", "data"),)
    outputs = (Port("arrival", "data", required=False), Port("count", "integer"))
    flow_primary = ("arrival",)
    payload_reference = "due"
    input_help = {"due": "Ticketed Due batch from Conveyor arrival window."}
    output_help = {
        "arrival": "One serialized record per track, preserving the camera and encoder tickets.",
        "count": "Number of arrivals serialized from the input batch.",
    }

    def process(self, inputs):
        batch = inputs["due"]
        payload = self.input_payloads["due"]
        if failed_input(ValuePacket(batch, payload)):
            return Result(
                {"arrival": NO_VALUE, "count": 0},
                passed=False,
                fail_reasons=["conveyor_due_batch_failed"],
                message="The arrival window batch failed",
            )
        if not isinstance(batch, dict) or batch.get("model") != "conveyor_due_arrivals_v1":
            raise ValidationError("Connect the Due batch from Conveyor arrival window", "due")
        rows, query = batch.get("items"), encoder_count(batch.get("encoder_count"))
        if (
            not isinstance(rows, list)
            or not 1 <= len(rows) <= 1024
            or type(batch.get("count")) is not int
            or batch["count"] != len(rows)
            or type(query) is not int
        ):
            raise ValidationError(
                "A serial batch needs 1–1024 arrivals and a whole query count", "due"
            )
        parent = validate_ticket(payload.get("ticket"))
        tracks = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValidationError("Each arrival needs a structured record", "due")
            track = row.get("track_id")
            if (
                not isinstance(track, str)
                or not track
                or track in tracks
                or type(encoder_count(row.get("crossing_encoder_count"))) is not int
                or type(encoder_count(row.get("arrival_encoder_count"))) is not int
                or type(row.get("window_query_count")) is not int
                or row["window_query_count"] != query
                or row.get("window_query_ticket") != parent
            ):
                raise ValidationError("Arrival tracks and encoder query evidence must agree", "due")
            validate_ticket(row.get("source_capture_after"))
            tracks.add(track)

        clock = getattr(self, "_clock", DIRECT_CLOCK)
        events = []
        for row in rows:
            ticket = clock.issue(self.id)
            value = {**deepcopy(row), "model": "conveyor_due_arrival_v1", "arrival_ticket": ticket}
            context = {**payload, "ticket": ticket, "parent_ticket": parent}
            events.append(ValuePacket(value, context))
        return Result(
            {"arrival": events[-1].value, "count": len(events)},
            payloads={"arrival": events[-1].payload},
            emissions={"arrival": events},
            message=f"{len(events)} due arrivals serialized",
        )
