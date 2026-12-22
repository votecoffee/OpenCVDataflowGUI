"""Reconcile exact barcode payloads and quantities against an inspection manifest."""

from collections import Counter

from .code_quality import symbol_quad
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_object
from .parameter_validation import ValidationError
from .result_graphics import ACCEPTED, REJECTED
from .tickets import ticket_key

_MAX_CODES = 1024
_MAX_TEXT = 4096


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


class VerifyBarcodeManifest(Block):
    type_id, title = "inspect.verify_barcode_manifest", "Verify barcode manifest"
    category = block_type = "Inspection"
    subtype = "Code reading"
    inputs = (
        Port("codes", "data"),
        Port("manifest", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("report", "data"), Port("match_fraction", "number"), Port("passed", "data"))
    defaults = {"required_counts": {}, "unlisted": "reject"}
    parameter_choices = {"unlisted": ("reject", "allow")}
    parameter_help = {
        "required_counts": 'Payload-to-quantity object, for example {"case-123": 2}.',
        "unlisted": "Allow reports unlisted payloads without failing. "
        "Listed quantities remain exact.",
    }
    input_help = {
        "codes": "Barcode reader's code records. Each record with decoded text counts once.",
        "manifest": "Optional payload-to-quantity object that overrides Required counts.",
    }
    output_help = {
        "report": "Expected and observed counts, including missing, surplus, and unlisted reads.",
        "match_fraction": "Matched required instances divided by required instances.",
        "passed": "True when all required quantities and the unlisted policy are satisfied.",
    }
    payload_reference = "codes"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _manifest(p["required_counts"], "required_counts", allow_empty=True)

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
        return Result(
            {"report": report, "match_fraction": fraction, "passed": not reasons},
            passed=not reasons, score=fraction, fail_reasons=reasons,
            message=f"{matched}/{required_count} required codes; "
                    f"{surplus_count} surplus and {unlisted_count} unlisted",
            drawings={name: GraphicDrawing(tuple(objects), source="codes")
                      for name, objects in layers.items()},
        )
