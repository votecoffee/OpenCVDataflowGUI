"""Reconcile barcode payloads, quantities, and positions against an inspection manifest."""

from collections import Counter

from .code_quality import symbol_quad
from .core import Block, Port, Result
from .fiducial_detection import projective_center
from .graphics_layers import GraphicDrawing, graphic_box, graphic_object
from .parameter_validation import ValidationError
from .result_graphics import ACCEPTED, REJECTED
from .tickets import ticket_key

_MAX_CODES = 1024
_MAX_TEXT = 4096
_MAX_PLACEMENTS = 32


def _manifest(value, *fields, allow_empty=False):
    if (
        not isinstance(value, dict)
        or len(value) > _MAX_CODES
        or (not allow_empty and not value)
        or any(
            not isinstance(text, str) or not 1 <= len(text) <= _MAX_TEXT
            or type(count) is not int or not 1 <= count <= _MAX_CODES
            for text, count in value.items()
        )
        or sum(value.values()) > _MAX_CODES
    ):
        raise ValidationError(
            f"Use a payload-to-quantity object with 1–{_MAX_CODES} required codes in total "
            f"and nonempty text up to {_MAX_TEXT} characters", *fields,
        )
    return Counter(value)


def _validate_placements(placements):
    field = "placements"
    if not isinstance(placements, list) or len(placements) > _MAX_PLACEMENTS:
        raise ValidationError(f"Use a list of at most {_MAX_PLACEMENTS} placements", field)
    rectangles = {}
    for placement in placements:
        if not isinstance(placement, dict) or placement.keys() != {"name", "text", "rectangle"}:
            raise ValidationError("Each placement needs a name, text, and rectangle", field)
        name, barcode, bounds = placement["name"], placement["text"], placement["rectangle"]
        if not isinstance(name, str) or not name.strip() or len(name) > 80 or name in rectangles:
            raise ValidationError(
                "Use distinct, nonempty placement names up to 80 characters", field,
            )
        if not isinstance(barcode, str) or not 1 <= len(barcode) <= _MAX_TEXT:
            raise ValidationError(f"Use barcode text of 1–{_MAX_TEXT} characters", field)
        if (
            not isinstance(bounds, (list, tuple)) or len(bounds) != 4
            or any(type(value) is not int or not 0 <= value <= 1_000_000 for value in bounds)
            or min(bounds[2:]) < 1
        ):
            raise ValidationError(
                "Use integer rectangles [x, y, width, height] with positive dimensions", field,
            )
        x, y, width, height = bounds
        for other, (ox, oy, right, bottom) in rectangles.items():
            if x < right and x + width > ox and y < bottom and y + height > oy:
                raise ValidationError(f"Placements {other!r} and {name!r} overlap", field)
        rectangles[name] = (x, y, x + width, y + height)


def _check_placements(placements, codes, spatial):
    width, height = spatial.get("image_size", (0, 0))
    slots = []
    for spec in placements:
        x, y, w, h = spec["rectangle"]
        status = "missing" if x + w <= width and y + h <= height else "unavailable"
        slots.append({**spec, "reads": [], "status": status})

    unlocated = []
    outside = []
    if width and height:
        for index, record in enumerate(codes):
            try:
                cx, cy = map(float, projective_center(symbol_quad(record, "Barcode")))
            except ValidationError:
                unlocated.append(index)
                continue
            if not (0 <= cx < width and 0 <= cy < height):
                unlocated.append(index)
                continue
            for slot in slots:
                x, y, w, h = slot["rectangle"]
                if slot["status"] != "unavailable" and x <= cx < x + w and y <= cy < y + h:
                    slot["reads"].append({
                        "index": index, "text": record["text"], "center": [cx, cy],
                    })
                    break
            else:
                outside.append(index)

    for slot in slots:
        reads = slot["reads"]
        if len(reads) > 1:
            slot["status"] = "ambiguous"
        elif reads:
            slot["status"] = "match" if reads[0]["text"] == slot["text"] else "wrong_text"
    unavailable = any(slot["status"] == "unavailable" for slot in slots)
    mismatched = [slot["name"] for slot in slots if slot["status"] not in ("match", "unavailable")]
    reasons = []
    if unavailable or unlocated:
        reasons.append({
            "code": "barcode_manifest_position_unavailable",
            "message": "Use in-frame placements and barcode reads with valid centers",
        })
    if mismatched:
        reasons.append({
            "code": "barcode_manifest_wrong_position",
            "message": f"{len(mismatched)} barcode placements did not match",
        })
    return {
        "image_size": [width, height] if width and height else None,
        "slots": slots, "unlocated_indices": unlocated, "outside_indices": outside,
        "passed": not reasons,
    }, reasons


class VerifyBarcodeManifest(Block):
    type_id, title = "inspect.verify_barcode_manifest", "Verify barcode manifest"
    category = block_type = "Inspection"
    subtype = "Code reading"
    inputs = (
        Port("codes", "data"),
        Port("manifest", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("report", "data"), Port("match_fraction", "number"), Port("passed", "data"))
    defaults = {"required_counts": {}, "unlisted": "reject", "placements": []}
    parameter_choices = {"unlisted": ("reject", "allow")}
    parameter_help = {
        "required_counts": 'Payload-to-quantity object, for example {"case-123": 2}.',
        "unlisted": "Allow reports unlisted payloads without failing. "
        "Listed quantities remain exact.",
        "placements": 'Optional named rectangles in reader pixels, for example '
        '[{"name": "Top label", "text": "case-123", "rectangle": [20, 10, 220, 90]}]. '
        "Each rectangle must contain the center of exactly one read with the expected text.",
    }
    input_help = {
        "codes": "Barcode reader's code records. Each record with decoded text counts once.",
        "manifest": "Optional payload-to-quantity object that overrides Required counts.",
    }
    output_help = {
        "report": "Expected and observed counts plus per-rectangle results when configured.",
        "match_fraction": "Matched required instances divided by required instances.",
        "passed": "True when the quantities, placement checks, and unlisted policy are satisfied.",
    }
    payload_reference = "codes"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _manifest(p["required_counts"], "required_counts", allow_empty=True)
        _validate_placements(p["placements"])

    def process(self, inputs):
        from_port = "manifest" in inputs
        code_ticket = self.input_payloads["codes"].get("ticket")
        expected_ticket = self.input_payloads.get("manifest", {}).get("ticket")
        if (
            code_ticket is not None and expected_ticket is not None
            and ticket_key(code_ticket) != ticket_key(expected_ticket)
        ):
            raise ValidationError("Barcode reads and manifest must use the same ticket")
        required = _manifest(inputs["manifest"]) if from_port else _manifest(
            self.parameters["required_counts"], "required_counts",
        )
        codes = inputs["codes"]
        if (
            not isinstance(codes, list)
            or len(codes) > _MAX_CODES
            or any(
                not isinstance(code, dict) or not isinstance(code.get("text"), str)
                or len(code["text"]) > _MAX_TEXT for code in codes
            )
        ):
            raise ValidationError(
                f"Use up to {_MAX_CODES} barcode reader records with decoded text"
            )

        observed = Counter(code["text"] for code in codes)
        missing = required - observed
        surplus = {text: quantity for text, quantity in (observed - required).items()
                   if text in required}
        unlisted = {text: quantity for text, quantity in observed.items() if text not in required}
        reject_unlisted = self.parameters["unlisted"] == "reject"
        missing_count, surplus_count, unlisted_count = map(sum, (
            missing.values(), surplus.values(), unlisted.values(),
        ))
        required_count = sum(required.values())
        matched = required_count - missing_count
        fraction = matched / required_count
        reasons = [
            {"code": code, "message": message}
            for count, code, message in (
                (missing_count, "barcode_manifest_missing",
                 f"{missing_count} required codes missing"),
                (surplus_count, "barcode_manifest_surplus",
                 f"{surplus_count} surplus listed codes"),
                (unlisted_count if reject_unlisted else 0, "barcode_manifest_unlisted",
                 f"{unlisted_count} unlisted codes"),
            )
            if count
        ]
        placements = self.parameters["placements"]
        placement_check = None
        if placements:
            spatial = self.input_payloads["codes"].get("spatial", {})
            placement_check, placement_reasons = _check_placements(placements, codes, spatial)
            reasons.extend(placement_reasons)
        report = {
            "model": "barcode_manifest_comparison_v1",
            "required_counts": dict(required),
            "observed_counts": dict(observed),
            "missing": dict(missing),
            "surplus": surplus,
            "unlisted": unlisted,
            "unlisted_policy": self.parameters["unlisted"],
            "required_count": required_count,
            "observed_count": len(codes),
            "matched_count": matched,
            "missing_count": missing_count,
            "surplus_count": surplus_count,
            "unlisted_count": unlisted_count,
            "passed": not reasons,
        }
        if placement_check is not None:
            report["placement_check"] = placement_check
        layers = {}
        if self.generate_graphics:
            for code in codes:
                text = code["text"]
                if text in surplus:
                    name, color = "Over-counted payloads", REJECTED
                elif text in required:
                    name, color = "Listed payloads", ACCEPTED
                elif reject_unlisted:
                    name, color = "Unlisted payloads", REJECTED
                else:
                    continue
                try:
                    corners = symbol_quad(code, "Barcode")
                except ValidationError:
                    # Inventory can be checked from a reader with no positional information.
                    continue
                layers.setdefault(name, []).extend((
                    graphic_object("polyline", corners, color, closed=True),
                    graphic_object("label", (corners.min(axis=0),), color, text=text),
                ))
            if placement_check:
                for slot in placement_check["slots"]:
                    status = slot["status"]
                    if status == "unavailable":
                        continue
                    x, y, w, h = slot["rectangle"]
                    color = ACCEPTED if status == "match" else REJECTED
                    layers.setdefault("Expected positions", []).extend((
                        graphic_box(x, y, w, h, color),
                        graphic_object(
                            "label", ((x + 3, y + 22),), color,
                            text=f"{slot['name']} ({status.replace('_', ' ')})",
                        ),
                    ))
        message = (
            f"{matched}/{required_count} required codes; "
            f"{surplus_count} surplus and {unlisted_count} unlisted"
        )
        if placement_check:
            placed = sum(slot["status"] == "match" for slot in placement_check["slots"])
            message += f"; {placed}/{len(placements)} placements"
        return Result(
            {"report": report, "match_fraction": fraction, "passed": not reasons},
            passed=not reasons, score=fraction, fail_reasons=reasons,
            message=message,
            drawings={name: GraphicDrawing(tuple(objects), source="codes")
                      for name, objects in layers.items()},
        )
