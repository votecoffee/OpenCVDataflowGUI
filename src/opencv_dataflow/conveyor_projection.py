"""Project a retained camera observation using subsequent encoder readings."""

import copy
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .clock_alignment import valid_clock_stamp
from .conveyor_tracking import encoder_count
from .core import Block, Port, Result
from .hand_eye_timing_file import valid_timing_label
from .outcomes import failed_input
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket
from .poses import local_offset, make_pose, validate_pose
from .selection import region_size


@dataclass(frozen=True)
class ConveyorSnapshot:
    count: int | float
    vector: tuple[float, float]
    size: tuple[int, int]
    geometry: dict
    ticket: dict | None
    capture_time: tuple[str, int] | None
    tracks: tuple


def _snapshot(value, payload):
    if not isinstance(value, dict) or value.get("model") != "conveyor_tracks_v1":
        raise ValidationError("Connect a conveyor_tracks_v1 snapshot", "tracks")
    reference, items = value.get("encoder_reference"), value.get("items")
    if (
        not isinstance(reference, dict)
        or type(reference.get("counter_modulus")) is not int
        or reference["counter_modulus"] != 0
    ):
        raise ValidationError("Use the tracker's unwrapped encoder mode for projection", "tracks")
    position = encoder_count(reference.get("count"))
    vector = np.asarray(reference.get("pixels_per_count"), dtype=float)
    if (
        position is None
        or vector.shape != (2,)
        or not np.isfinite(vector).all()
        or not 0 < math.hypot(*vector) < math.inf
    ):
        raise ValidationError(
            "Snapshot needs an encoder position and finite motion vector", "tracks"
        )
    size = region_size({"model": "image_region_v1", "image_size": reference.get("image_size")})
    if not isinstance(items, list) or len(items) > 128 or value.get("count") != len(items):
        raise ValidationError("Use a consistent track collection with at most 128 items", "tracks")
    geometry = {key: payload[key] for key in ("spatial", "pyramid") if key in payload}
    retained, seen = [], set()
    for item in items:
        identifier = item.get("track_id") if isinstance(item, dict) else None
        if not isinstance(identifier, str) or not 1 <= len(identifier) <= 256 or identifier in seen:
            raise ValidationError("Track IDs must be unique and nonempty", "tracks")
        seen.add(identifier)
        pose = validate_pose(item.get("pose"))
        if list(size) != pose["target_size"] or pose["target_payload"].get(
            "spatial"
        ) != geometry.get("spatial"):
            raise ValidationError("Track poses must use the snapshot camera frame", "tracks")
        retained.append(
            (identifier, pose["source_to_target"], encoder_count(item.get("last_observed_encoder")))
        )
    timing = payload.get("capture_time", payload.get("recorded_rgbd"))
    capture_time = None
    if isinstance(timing, dict):
        clock, stamp = timing.get("clock"), timing.get("timestamp_ns")
        if valid_timing_label(clock) and valid_clock_stamp(stamp):
            capture_time = (clock, stamp)
    return ConveyorSnapshot(
        position,
        tuple(float(v) for v in vector),
        tuple(size),
        copy.deepcopy(geometry),
        copy.deepcopy(payload.get("ticket")),
        capture_time,
        tuple(retained),
    )


def projection_plot(size, items, line=(), crossings=()):
    image = np.full((300, 640, 3), 24, np.uint8)
    width, height = size
    origins = [item["pose"]["origin"] for item in items]
    extent = np.array([[0, 0], [width - 1, height - 1], *origins, *line], dtype=float)
    low, high = extent.min(axis=0), extent.max(axis=0)
    span = np.maximum(high - low, 1)
    factor = min(530 / span[0], 200 / span[1])

    def location(point):
        return tuple(np.rint((np.asarray(point) - low) * factor + [42, 48]).astype(int))

    cv2.rectangle(image, location((0, 0)), location((width - 1, height - 1)), (165, 165, 165), 1)
    cv2.putText(image, "Camera field", (42, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)
    if len(line):
        cv2.line(image, location(line[0]), location(line[1]), (210, 105, 225), 2)
        cv2.putText(
            image, "Inspection line", (360, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 105, 225), 1
        )
    for index, (origin, item) in enumerate(zip(origins, items, strict=True), 1):
        x, y = location(origin)
        color = (50, 195, 255) if item["in_frame"] else (245, 180, 85)
        cv2.drawMarker(image, (x, y), color, cv2.MARKER_CROSS, 11, 1)
        cv2.putText(image, str(index), (x + 7, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    for point in crossings:
        cv2.circle(image, location(point), 7, (70, 230, 125), 2)
    return image


class ProjectConveyorTracks(Block):
    type_id, title = "sequence.project_conveyor_tracks", "Project conveyor tracks"
    category = block_type = "Sequence"
    subtype = "Object tracking"
    description = "Update stored conveyor poses from a later unwrapped encoder reading."
    requires_serial_execution = sequence_memory = process_inputs_readonly = True
    inputs = (
        Port("tracks", "data", required=False),
        Port("encoder", "number", required=False),
        Port("reset", "boolean", required=False),
    )
    outputs = (Port("projection", "data", required=False), Port("report", "data"))
    defaults = {"maximum_travel_pixels": 1000.0}
    parameter_ranges = {"maximum_travel_pixels": NumericRange(0.001, 100_000)}
    parameter_help = {
        "maximum_travel_pixels": "Maximum net travel after the last actual detection of each track."
    }
    input_help = {
        "tracks": "Optional fresh snapshot from Track conveyor parts in unwrapped encoder mode.",
        "encoder": "Query count from the same continuous unwrapped encoder.",
        "reset": "Clear the stored snapshot, for example after an encoder reset.",
    }
    output_help = {
        "projection": "Predicted camera-plane poses, including offscreen positions within limits.",
        "report": "Camera ticket, query count, displacement and withheld track IDs.",
    }
    flow_primary = ("projection",)
    payload_reference = "encoder"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def reset_runtime(self):
        self._latest = None

    def close(self):
        self.reset_runtime()

    def copy_runtime_from(self, other):
        self._latest = copy.deepcopy(other._latest)

    def _failed(self, name, inputs):
        return failed_input(ValuePacket(inputs[name], self.input_payloads[name]))

    def _result(
        self, status, message, *, projection=NO_VALUE, details=None, failure=False, graphics=None
    ):
        report = {
            "model": "conveyor_projection_report_v1",
            "status": status,
            "source_capture_ticket": self._latest.ticket if self._latest else None,
            **(details or {}),
        }
        return Result(
            {"projection": projection, "report": report},
            payloads=({"projection": self._latest.geometry} if projection is not NO_VALUE else {}),
            passed=not failure,
            fail_reasons=[f"conveyor_projection_{status}"] if failure else [],
            message=message,
            graphics=graphics or {},
        )

    def process(self, inputs):
        if inputs.get("reset", False):
            self.reset_runtime()
        if "tracks" in inputs:
            if self._failed("tracks", inputs):
                self.reset_runtime()
                return self._result("snapshot_rejected", "Track snapshot failed", failure=True)
            incoming = _snapshot(inputs["tracks"], self.input_payloads["tracks"])
            previous = self._latest.capture_time if self._latest else None
            if incoming.capture_time and previous:
                clock, stamp = incoming.capture_time
                if clock == previous[0] and stamp < previous[1]:
                    return self._result(
                        "older_snapshot",
                        "Track snapshot predates the retained capture",
                        failure=True,
                    )
            self._latest = incoming
        if "encoder" not in inputs:
            return self._result("waiting_for_query", "Waiting for an encoder reading")
        snapshot = self._latest
        if snapshot is None:
            return self._result("waiting_for_tracks", "Waiting for a track snapshot")
        query = encoder_count(inputs["encoder"])
        if query is None or self._failed("encoder", inputs):
            return self._result(
                "encoder_rejected", "Encoder query is invalid or failed", failure=True
            )

        limit = self.parameters["maximum_travel_pixels"]
        px, py = snapshot.vector
        scale = math.hypot(px, py)
        delta = query - snapshot.count
        if abs(delta) * scale > limit:
            return self._result(
                "query_outside_horizon",
                "Encoder query exceeds the snapshot travel limit",
                details={"anchor_encoder": snapshot.count, "query_encoder": query},
                failure=True,
            )
        displacement = (px * delta, py * delta)
        shift = local_offset(*displacement, 0)
        width, height = snapshot.size
        items, expired, unknown = [], [], []
        for identifier, matrix, last_count in snapshot.tracks:
            if last_count is None:
                unknown.append(identifier)
                continue
            travel = abs(query - last_count) * scale
            if travel > limit:
                expired.append(identifier)
                continue
            pose = make_pose(
                shift @ np.asarray(matrix),
                list(snapshot.size),
                snapshot.geometry,
                track_id=identifier,
                predicted=True,
            )
            x, y = pose["origin"]
            items.append(
                {
                    "track_id": identifier,
                    "pose": pose,
                    "observed": False,
                    "in_frame": 0 <= x <= width - 1 and 0 <= y <= height - 1,
                    "last_observed_encoder": last_count,
                    "travel_pixels": travel,
                }
            )

        details = {
            "anchor_encoder": snapshot.count,
            "query_encoder": query,
            "displacement_pixels": list(displacement),
            "expired_tracks": expired,
            "unknown_observation_tracks": unknown,
        }
        projection = {
            "model": "conveyor_projection_v1",
            "items": items,
            "count": len(items),
            "image_size": list(snapshot.size),
            "query_encoder": query,
            "pixels_per_count": list(snapshot.vector),
            "source_capture_ticket": snapshot.ticket,
        }
        graphics = (
            {"Conveyor projection": projection_plot(snapshot.size, items)}
            if self.capture_graphics
            else {}
        )
        return self._result(
            "projected" if items else "no_tracks",
            f"Projected {len(items)} tracks",
            projection=projection,
            details=details,
            graphics=graphics,
        )
