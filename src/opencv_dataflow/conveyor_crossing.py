"""Report directional crossings of a finite downstream inspection line."""

import copy
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .conveyor_projection import projection_plot
from .conveyor_tracking import encoder_count
from .core import Block, Port, Result
from .outcomes import failed_input
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket
from .selection import region_size

_DIRECTIONS = ("positive_to_negative", "negative_to_positive", "either")


@dataclass(frozen=True)
class _Side:
    point: tuple
    distance: float
    encoder: int | float
    query_ticket: dict | None
    capture_ticket: dict | None
    vector: np.ndarray | None


def _line(parameters):
    points = np.asarray([parameters["line_start"], parameters["line_end"]], dtype=float)
    if points.shape != (2, 2) or not np.isfinite(points).all() or np.max(np.abs(points)) > 1e7:
        raise ValidationError("Enter two finite image-plane endpoints", "line_start", "line_end")
    tangent = points[1] - points[0]
    length = float(np.hypot(*tangent))
    if length < 1e-6:
        raise ValidationError(
            "The inspection line needs distinct endpoints", "line_start", "line_end"
        )
    unit = tangent / length
    return points, unit, np.array([-unit[1], unit[0]]), length


def _within_segment(point, origin, tangent, length):
    along = float((point - origin) @ tangent)
    return -1e-9 <= along <= length + 1e-9


def _earlier_crossing_offset(before, delta, line):
    """Estimate the earlier model's crossing offset from the bracket start."""
    if before.vector is None:
        return None
    endpoints, tangent, normal, length = line
    with np.errstate(over="ignore", invalid="ignore"):
        normal_motion = float(before.vector @ normal)
    if not np.isfinite(normal_motion) or abs(normal_motion) <= 1e-12:
        return None
    offset = -Fraction(before.distance) / Fraction(normal_motion)
    if not 0 <= offset / delta <= 1:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        point = np.asarray(before.point) + before.vector * float(offset)
        supported = _within_segment(point, endpoints[0], tangent, length)
    return offset if supported else None


def _items(value):
    if not isinstance(value, dict) or value.get("model") != "conveyor_projection_v1":
        raise ValidationError("Connect a conveyor_projection_v1 result", "projection")
    encoder = encoder_count(value.get("query_encoder"))
    items = value.get("items")
    if (
        encoder is None
        or not isinstance(items, list)
        or len(items) > 128
        or value.get("count") != len(items)
    ):
        raise ValidationError("Projection needs a query encoder and up to 128 tracks", "projection")
    positions = {}
    for item in items:
        name = item.get("track_id") if isinstance(item, dict) else None
        if not isinstance(name, str) or not 1 <= len(name) <= 256 or name in positions:
            raise ValidationError("Use unique track IDs in the projection", "projection")
        pose = item.get("pose")
        if not isinstance(pose, dict) or pose.get("model") != "image_pose_v1":
            raise ValidationError("Projected tracks require image-plane poses", "projection")
        origin = np.asarray(pose.get("origin"), dtype=float)
        if origin.shape != (2,) or not np.isfinite(origin).all() or np.max(np.abs(origin)) > 1e7:
            raise ValidationError("Projected track origin is invalid", "projection")
        positions[name] = origin
    vector = None
    if "pixels_per_count" in value:
        vector = np.asarray(value["pixels_per_count"], dtype=float)
        if vector.shape != (2,) or not np.isfinite(vector).all():
            raise ValidationError(
                "Projection motion must be a finite [dx, dy] per count", "projection"
            )
    return encoder, positions, vector


def _bracket_diagnostic(name, before, query, reason, **details):
    return {
        "track_id": name,
        "reason": reason,
        "encoder_before": before.encoder,
        "query_ticket_before": before.query_ticket,
        "source_capture_before": before.capture_ticket,
        **query,
        **details,
    }


def _query_details(value, payload):
    return {
        "encoder_after": encoder_count(value.get("query_encoder")),
        "query_ticket_after": payload.get("ticket"),
        "source_capture_after": value.get("source_capture_ticket"),
    }


class ConveyorLineCrossings(Block):
    type_id, title = "sequence.conveyor_line_crossings", "Conveyor inspection line"
    category = block_type = "Sequence"
    subtype = "Object tracking"
    description = "Report where projected parts cross a directed camera-plane segment."
    requires_serial_execution = sequence_memory = process_inputs_readonly = True
    inputs = (
        Port("projection", "data", required=False),
        Port("projection_report", "data", required=False),
        Port("reset", "boolean", required=False),
    )
    outputs = (Port("crossings", "data", required=False), Port("report", "data"))
    defaults = {
        "line_start": [141.0, 48.0],
        "line_end": [141.0, 78.0],
        "direction": "positive_to_negative",
        "deadband_pixels": 0.5,
        "maximum_bracket_counts": 1000.0,
        "maximum_estimate_shift_counts": 0.0,
        "maximum_crossings": 4096,
    }
    parameter_choices = {"direction": _DIRECTIONS}
    parameter_ranges = {
        "deadband_pixels": NumericRange(0, 1000),
        "maximum_bracket_counts": NumericRange(0.001, 2**31),
        "maximum_estimate_shift_counts": NumericRange(0, 2**31),
        "maximum_crossings": NumericRange(1, 65_536, whole=True),
    }
    parameter_help = {
        "line_start": "Start of the finite inspection line in camera-plane pixels.",
        "line_end": "End of the line. Start-to-end defines the positive side by cross product.",
        "deadband_pixels": "Distance each side of the line before a new side is confirmed.",
        "maximum_bracket_counts": "Maximum encoder distance between confirmed opposite sides.",
        "maximum_estimate_shift_counts": (
            "Positive limits require both estimates to cross within the bracket and this many "
            "counts of each other. Zero reports the comparison without gating."
        ),
        "maximum_crossings": "Most unique track IDs to remember until Reset.",
    }
    input_help = {
        "projection": "Conveyor projection with encoder query and camera tickets.",
        "projection_report": "Report to clear the bracket when projection is unavailable.",
        "reset": "Clear the count and the remembered sides.",
    }
    output_help = {
        "crossings": "One qualified crossing estimate per track until reset.",
        "report": "Current tracks, last crossings, and bracket diagnostics.",
    }
    payload_reference = "projection"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def reset_runtime(self):
        self._previous = {}
        self._seen = set()
        self._last_crossings = []
        self._geometry = None
        self._settings = None
        self._overflowed = False

    def close(self):
        self.reset_runtime()

    def copy_runtime_from(self, other):
        self._previous = copy.deepcopy(other._previous)
        self._seen = other._seen.copy()
        self._last_crossings = copy.deepcopy(other._last_crossings)
        self._geometry = copy.deepcopy(other._geometry)
        self._settings = copy.deepcopy(other._settings)
        self._overflowed = other._overflowed

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        _line(self.parameters if parameters is None else parameters)

    def _discarded_tracks(self, query, reason, exclude=()):
        return [
            _bracket_diagnostic(name, before, query, reason)
            for name, before in self._previous.items()
            if name not in self._seen and name not in exclude
        ]

    def _result(
        self,
        status,
        message,
        events=(),
        *,
        active=0,
        skipped=0,
        diagnostics=(),
        chart=None,
        failure=False,
    ):
        report = {
            "model": "conveyor_crossing_report_v1",
            "status": status,
            "active_tracks": active,
            "new_crossings": len(events),
            "total_crossings": len(self._seen),
            "skipped_encoder_brackets": skipped,
            "last_crossings": copy.deepcopy(self._last_crossings),
            "diagnostics": copy.deepcopy(list(diagnostics)),
        }
        crossings = (
            {
                "model": "conveyor_crossings_v1",
                "image_size": list(self._geometry[0]),
                "line": copy.deepcopy([self.parameters["line_start"], self.parameters["line_end"]]),
                "count": len(events),
                "items": list(events),
            }
            if events
            else NO_VALUE
        )
        return Result(
            {"crossings": crossings, "report": report},
            passed=not failure,
            fail_reasons=[f"conveyor_crossing_{status}"] if failure else [],
            message=message,
            graphics={"Inspection line": chart} if chart is not None else {},
        )

    def process(self, inputs):
        p = self.parameters
        if inputs.get("reset") or self._settings != p:
            self.reset_runtime()
            self._settings = copy.deepcopy(p)
        if self._overflowed:
            return self._result(
                "capacity", "Crossing history is full. Reset before reuse", failure=True
            )
        if "projection" not in inputs:
            diagnostics = []
            if "projection_report" in inputs:
                report = inputs["projection_report"]
                payload = self.input_payloads["projection_report"]
                trusted_report = (
                    isinstance(report, dict)
                    and report.get("model") == "conveyor_projection_report_v1"
                )
                query = _query_details(report if trusted_report else {}, payload)
                if trusted_report:
                    query["projection_status"] = report.get("status")
                diagnostics = self._discarded_tracks(query, "projection_unavailable")
                self._previous.clear()
                if failed_input(ValuePacket(report, payload)):
                    return self._result(
                        "projection_failed",
                        "Conveyor projection failed",
                        diagnostics=diagnostics,
                        failure=True,
                    )
            return self._result(
                "waiting", "Waiting for conveyor projections", diagnostics=diagnostics
            )
        value = inputs["projection"]
        payload = self.input_payloads["projection"]
        query = _query_details(value if isinstance(value, dict) else {}, payload)
        if failed_input(ValuePacket(value, payload)):
            diagnostics = self._discarded_tracks(query, "projection_unavailable")
            self._previous.clear()
            return self._result(
                "projection_failed",
                "Conveyor projection failed",
                diagnostics=diagnostics,
                failure=True,
            )
        count, positions, vector = _items(value)
        size = region_size({"image_size": value.get("image_size"), "model": "image_region_v1"})
        geometry = (size, payload.get("spatial"), payload.get("pyramid"))
        diagnostics = []
        if geometry != self._geometry:
            diagnostics.extend(self._discarded_tracks(query, "projection_grid_changed"))
            self._previous.clear()
            self._last_crossings.clear()
            self._geometry = copy.deepcopy(geometry)

        diagnostics.extend(self._discarded_tracks(query, "track_missing", positions))
        line = _line(p)
        endpoints, tangent, normal, length = line
        maximum_shift = float(p["maximum_estimate_shift_counts"])
        current, events = {}, []
        skipped = 0
        for name, point in positions.items():
            previous = self._previous.get(name)
            distance = float((point - endpoints[0]) @ normal)
            direction = (
                "positive_to_negative"
                if previous and previous.distance > 0
                else "negative_to_positive"
            )
            if abs(distance) <= p["deadband_pixels"]:
                if previous:
                    current[name] = previous
                    if (
                        previous.distance * distance < 0
                        and name not in self._seen
                        and p["direction"] in ("either", direction)
                    ):
                        diagnostics.append(
                            _bracket_diagnostic(
                                name,
                                previous,
                                query,
                                "crossing_waiting_in_deadband",
                                direction=direction,
                                signed_distance_before_pixels=previous.distance,
                                signed_distance_after_pixels=distance,
                                deadband_pixels=p["deadband_pixels"],
                            )
                        )
                continue
            side = _Side(
                tuple(point),
                distance,
                count,
                payload.get("ticket"),
                value.get("source_capture_ticket"),
                vector,
            )
            current[name] = side
            if not previous or previous.distance * distance > 0 or name in self._seen:
                continue
            if p["direction"] not in ("either", direction):
                diagnostics.append(
                    _bracket_diagnostic(
                        name, previous, query, "direction_filtered", direction=direction
                    )
                )
                continue
            delta = Fraction(count) - Fraction(previous.encoder)
            if not delta or abs(delta) > p["maximum_bracket_counts"]:
                skipped += 1
                reason = "encoder_count_unchanged" if not delta else "bracket_too_wide"
                span = abs(delta)
                diagnostics.append(
                    _bracket_diagnostic(
                        name,
                        previous,
                        query,
                        reason,
                        bracket_counts=int(span) if span.denominator == 1 else float(span),
                        maximum_bracket_counts=p["maximum_bracket_counts"],
                        direction=direction,
                    )
                )
                continue
            start = np.asarray(previous.point)
            start_distance = previous.distance
            basis = "projected_samples"
            if vector is not None:
                # Rewind the current estimate along the belt. A camera correction can
                # move the estimate across the line without crossing during this bracket.
                with np.errstate(over="ignore", invalid="ignore"):
                    start = point - vector * float(delta)
                    start_distance = float((start - endpoints[0]) @ normal)
                if not np.isfinite(start_distance) or (
                    np.sign(previous.distance) * start_distance < -1e-9
                ):
                    diagnostics.append(
                        _bracket_diagnostic(
                            name,
                            previous,
                            query,
                            "encoder_motion_does_not_bracket",
                            projected_before_pixels=np.asarray(previous.point).tolist(),
                            projected_after_pixels=point.tolist(),
                            rewound_start_pixels=start.tolist()
                            if np.isfinite(start).all()
                            else None,
                            direction=direction,
                        )
                    )
                    continue
                basis = "encoder_motion"
                if abs(start_distance) <= 1e-9:
                    start_distance = 0.0
            start_exact = Fraction(start_distance)
            fraction = start_exact / (start_exact - Fraction(distance))
            crossing = start + float(fraction) * (point - start)
            if not _within_segment(crossing, endpoints[0], tangent, length):
                diagnostics.append(
                    _bracket_diagnostic(
                        name,
                        previous,
                        query,
                        "intersection_outside_segment",
                        point_pixels=crossing.tolist(),
                        direction=direction,
                    )
                )
                continue
            current_offset = fraction * delta
            earlier_offset = (
                _earlier_crossing_offset(previous, delta, line) if vector is not None else None
            )
            shift = float(current_offset - earlier_offset) if earlier_offset is not None else None
            agreement = {
                "earlier_offset_counts": float(earlier_offset)
                if earlier_offset is not None
                else None,
                "current_offset_counts": float(current_offset),
                "shift_counts": shift,
            }
            reason = None
            if maximum_shift:
                if vector is None or previous.vector is None:
                    reason = "motion_estimate_unavailable"
                elif shift is None:
                    reason = "earlier_estimate_does_not_bracket"
                elif abs(shift) > maximum_shift:
                    reason = "crossing_estimate_shift_exceeded"
            if reason:
                diagnostics.append(
                    _bracket_diagnostic(
                        name,
                        previous,
                        query,
                        reason,
                        estimate_agreement=agreement,
                        maximum_estimate_shift_counts=maximum_shift,
                        direction=direction,
                    )
                )
                continue
            crossing_count = Fraction(previous.encoder) + current_offset
            events.append(
                {
                    "track_id": name,
                    "direction": direction,
                    "point_pixels": crossing.tolist(),
                    "crossing_encoder_count": round(crossing_count),
                    "bracket_basis": basis,
                    "bracket_start_pixels": start.tolist(),
                    "estimate_agreement": agreement,
                    "encoder_before": previous.encoder,
                    "encoder_after": count,
                    "fraction": float(fraction),
                    "query_ticket_before": previous.query_ticket,
                    "query_ticket_after": side.query_ticket,
                    "source_capture_before": previous.capture_ticket,
                    "source_capture_after": side.capture_ticket,
                    "predicted": True,
                }
            )
        self._previous = current
        if len(self._seen) + len(events) > p["maximum_crossings"]:
            self._overflowed = True
            return self._result(
                "capacity",
                "Crossing history is full. Reset before reuse",
                active=len(positions),
                diagnostics=diagnostics,
                failure=True,
            )
        self._seen.update(event["track_id"] for event in events)
        if events:
            self._last_crossings = copy.deepcopy(events)
        chart = None
        if self.capture_graphics:
            chart = projection_plot(
                size,
                value["items"],
                endpoints,
                [event["point_pixels"] for event in self._last_crossings],
            )
        return self._result(
            "crossed" if events else "monitoring",
            f"{len(events)} new crossings",
            events,
            active=len(positions),
            skipped=skipped,
            diagnostics=diagnostics,
            chart=chart,
        )
