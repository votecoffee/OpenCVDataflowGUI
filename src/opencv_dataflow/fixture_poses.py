"""Check image-plane part poses against a configured fixture layout."""

import math

import numpy as np

from .core import Block, Port, Result
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_box, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .poses import pose_for_image, projected_rectangle
from .result_graphics import ACCEPTED, REJECTED
from .tickets import ticket_key

_MAX_ITEMS = 256
_OPTIONAL = (150, 150, 150)
_DRAWING = "Fixture poses"
_FAILURES = {
    "missing": ("fixture.missing_part", "required slots are empty"),
    "duplicate": ("fixture.multiple_parts", "slots contain multiple detections"),
    "angle": ("fixture.angle_out_of_range", "parts exceed the angle tolerance"),
    "footprint": ("fixture.footprint_clearance", "slots have insufficient footprint clearance"),
}


def validate_slots(slots):
    if not isinstance(slots, list) or len(slots) > _MAX_ITEMS:
        raise ValidationError("Slots must be a list of up to 256 records", "slots")
    ids, bounds = set(), []
    for slot in slots:
        if (
            not isinstance(slot, dict)
            or not {"id", "bounds"} <= slot.keys()
            or (slot.keys() - {"id", "bounds", "expected_angle", "required"})
        ):
            raise ValidationError("Each slot needs an ID and bounds", "slots")
        name, box = slot["id"], slot["bounds"]
        if not isinstance(name, str) or not name.strip() or len(name) > 64 or name in ids:
            raise ValidationError("Use distinct nonempty slot IDs of up to 64 characters", "slots")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(value) is not int or not 0 <= value <= 1_000_000 for value in box)
            or min(box[2:]) == 0
        ):
            raise ValidationError("Slot bounds need integer [x, y, width, height]", "slots")
        angle = slot.get("expected_angle", 0)
        if type(angle) not in (int, float) or not -360 <= angle <= 360:
            raise ValidationError("Slot expected angles must be from -360 to 360 degrees", "slots")
        if type(slot.get("required", True)) is not bool:
            raise ValidationError("Slot required must be a Boolean", "slots")
        x, y, width, height = box
        for left, top, right, bottom in bounds:
            if x < right and left < x + width and y < bottom and top < y + height:
                raise ValidationError("Slot rectangles must not overlap", "slots")
        ids.add(name)
        bounds.append((x, y, x + width, y + height))


def check_ticket(image_ticket, other):
    if (
        image_ticket is not None
        and other is not None
        and ticket_key(image_ticket) != ticket_key(other)
    ):
        raise ValidationError("Fixture poses must belong to the current image ticket")


def measured_poses(matches, image, image_ticket, footprint):
    if isinstance(matches, dict) and matches.get("model") == "pattern_matches_v1":
        matches = matches.get("items")
    if not isinstance(matches, list) or len(matches) > _MAX_ITEMS:
        raise ValidationError("Connect pattern matches or a list of up to 256 image poses")
    for index, match in enumerate(matches):
        pose = match.get("pose", match) if isinstance(match, dict) else match
        if not isinstance(pose, dict) or pose.get("model") != "image_pose_v1":
            raise ValidationError("Each fixture detection needs an image pose")
        converted = pose_for_image(pose, image)
        check_ticket(image_ticket, pose.get("target_payload", {}).get("ticket"))
        item = {
            "index": index,
            "origin": converted["origin"],
            "angle_degrees": converted["angle_degrees"],
        }
        if footprint:
            matrix = np.asarray(converted["source_to_target"])
            item["footprint"] = projected_rectangle(
                footprint, matrix, label="Fixture footprint",
            ).tolist()
        yield item


def inspect_slot(slot, detections, period, tolerance, minimum_clearance):
    required, nominal = slot.get("required", True), slot.get("expected_angle", 0)
    row = {
        "id": slot["id"],
        "bounds": slot["bounds"],
        "required": required,
        "expected_angle": nominal,
        "detections": detections,
    }
    if not detections:
        row["status"] = "missing" if required else "empty"
    elif len(detections) > 1:
        row["status"] = "duplicate"
    else:
        deviation = (detections[0]["angle_degrees"] - nominal + period / 2) % period - period / 2
        row["angle_error"] = deviation
        row["status"] = "pass" if abs(deviation) <= tolerance + 1e-9 else "angle"
        if "footprint" in detections[0]:
            x, y, width, height = slot["bounds"]
            polygon = np.asarray(detections[0]["footprint"])
            left, top = polygon.min(axis=0)
            right, bottom = polygon.max(axis=0)
            distances = {
                "left": left - x, "top": top - y,
                "right": x + width - 1 - right, "bottom": y + height - 1 - bottom,
            }
            edge = min(distances, key=distances.get)
            clearance = float(distances[edge])
            footprint_passed = clearance >= minimum_clearance - 1e-6
            row.update(
                footprint_clearance=clearance, footprint_limiting_edge=edge,
                footprint_passed=footprint_passed,
            )
            if not footprint_passed and row["status"] == "pass":
                row["status"] = "footprint"
    return row


def slot_drawings(rows, unexpected):
    objects = []
    for row in rows:
        x, y, width, height = row["bounds"]
        status = row["status"]
        color = ACCEPTED if status == "pass" else _OPTIONAL if status == "empty" else REJECTED
        label = row["id"]
        if status in ("pass", "angle"):
            label += f" {row['detections'][0]['angle_degrees']:+.1f} deg"
        elif status == "footprint":
            label += f" {row['footprint_clearance']:+.1f} px"
        elif status != "empty":
            label += f" {status}"
        objects.extend(
            (
                graphic_box(x, y, width, height, color),
                graphic_object("text", [(x + 3, y + 13)], color, text=label, thickness=1),
            )
        )
        for item in row["detections"]:
            cx, cy = item["origin"]
            angle = math.radians(item["angle_degrees"])
            radius = min(width, height, 100) / 3
            tip = (cx + radius * math.cos(angle), cy - radius * math.sin(angle))
            objects.append(graphic_object("arrow", [(cx, cy), tip], color))
            if "footprint" in item:
                objects.append(graphic_object("polyline", item["footprint"], color, closed=True))
    for item in unexpected:
        objects.append(graphic_object("marker", [item["origin"]], REJECTED))
        if "footprint" in item:
            objects.append(graphic_object("polyline", item["footprint"], REJECTED, closed=True))
    return GraphicDrawing(tuple(objects))


class VerifyFixturePoses(Block):
    """Assign part poses to fixture slots and check occupancy and orientation."""

    type_id, title, subtype = "inspect.verify_fixture_poses", "Verify fixture poses", "Poses"
    category = block_type = "Inspection"
    inputs = (Port("image"), Port("matches", "data"))
    outputs = (Port("image"), Port("report", "data"))
    defaults = {
        "slots": [], "angle_period": "360", "angle_tolerance": 10.0,
        "footprint": [], "minimum_clearance": 0.0,
    }
    parameter_choices = {"angle_period": ("360", "180", "90")}
    parameter_ranges = {
        "angle_tolerance": NumericRange(0, 180), "minimum_clearance": NumericRange(0, 10000),
    }
    parameter_help = {
        "slots": "List of {id, bounds: [x,y,width,height], expected_angle: 0, required: true}. "
        "Use nonoverlapping source-grid rectangles. Angle and required are optional.",
        "angle_period": "Degrees per equivalent orientation. Use 180 or 90 for part symmetry.",
        "angle_tolerance": "Maximum absolute angle error in degrees. The endpoint is included.",
        "footprint": "Pose-local [x,y,width,height] rectangle. Leave empty for an origin check.",
        "minimum_clearance": "Required clearance in source pixels from the pocket boundary.",
    }
    input_help = {
        "image": "Original view in the fixture's configured pixel grid.",
        "matches": "Pattern match record or a list of image_pose_v1 poses for the same view.",
    }
    output_help = {
        "image": "Original image. Review slot bounds and orientation arrows in the result image.",
        "report": "Ordered slots, pose and clearance measurements, and outside detections.",
    }
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        values = self.parameters if parameters is None else parameters
        validate_slots(values["slots"])
        footprint = values["footprint"]
        if not isinstance(footprint, list) or (
            footprint and (
                len(footprint) != 4
                or any(type(value) not in (float, int) or not -10000 <= value <= 10000
                       for value in footprint)
                or min(footprint[2:]) <= 0
            )
        ):
            raise ValidationError("Enter [x,y,width,height] with positive dimensions", "footprint")
        if values["minimum_clearance"] > 0 and not footprint:
            raise ValidationError("A clearance requires a local footprint", "minimum_clearance")
        if values["angle_tolerance"] > int(values["angle_period"]) / 2:
            raise ValidationError(
                "Angle tolerance cannot exceed half the period", "angle_tolerance"
            )

    def process(self, inputs):
        image = inputs["image"]
        height, width = image.shape[:2]
        slots = self.parameters["slots"]
        if not slots:
            raise ValidationError("Configure at least one fixture slot", "slots")
        if any(x + w > width or y + h > height for x, y, w, h in (s["bounds"] for s in slots)):
            raise ValidationError("Fixture slots must fit the source image", "slots")
        image_ticket = self.input_payloads["image"].get("ticket")
        check_ticket(image_ticket, self.input_payloads["matches"].get("ticket"))
        groups, unexpected = [[] for _ in slots], []
        footprint = self.parameters["footprint"]
        for detection in measured_poses(inputs["matches"], image, image_ticket, footprint):
            cx, cy = detection["origin"]
            for slot, group in zip(slots, groups, strict=True):
                x, y, w, h = slot["bounds"]
                if x <= cx < x + w and y <= cy < y + h:
                    group.append(detection)
                    break
            else:
                unexpected.append(detection)
        period = int(self.parameters["angle_period"])
        tolerance = self.parameters["angle_tolerance"]
        clearance = self.parameters["minimum_clearance"]
        rows = [
            inspect_slot(slot, group, period, tolerance, clearance)
            for slot, group in zip(slots, groups, strict=True)
        ]
        counts = {status: sum(row["status"] == status for row in rows) for status in _FAILURES}
        counts["footprint"] = sum(row.get("footprint_passed") is False for row in rows)
        reasons = [
            {"code": code, "message": f"{counts[status]} {label}"}
            for status, (code, label) in _FAILURES.items()
            if counts[status]
        ]
        if unexpected:
            reasons.append(
                {
                    "code": "fixture.unexpected_part",
                    "message": f"{len(unexpected)} poses outside all slots",
                }
            )
        report = {
            "model": "fixture_pose_report_v1",
            "image_size": [width, height],
            "slots": rows,
            "unexpected": unexpected,
            "angle_period": period,
            "angle_tolerance": tolerance,
            "passed": not reasons,
        }
        if footprint:
            report.update(footprint=footprint, minimum_clearance=clearance)
        drawings, previews = {}, {}
        if self.generate_graphics:
            drawing = slot_drawings(rows, unexpected)
            drawings[_DRAWING] = drawing
            if self.capture_graphics:
                preview = overlay_image(image)
                transform = np.eye(3)
                for obj in drawing.objects:
                    draw_object(preview, obj, transform)
                previews[_DRAWING] = preview
        return Result(
            {"image": image, "report": report},
            graphics=previews,
            passed=report["passed"],
            fail_reasons=reasons,
            drawings=drawings,
            message=f"{sum(s['status'] == 'pass' for s in rows)} of {len(slots)} slots matched"
            + (f", {len(unexpected)} outside" if unexpected else ""),
        )
