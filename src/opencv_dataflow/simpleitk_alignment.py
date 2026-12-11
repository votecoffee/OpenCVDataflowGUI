"""Typed medical image compatibility checks for native processing blocks."""

from .parameter_validation import ValidationError
from .simpleitk_image import pixel_types, require_medical, same_geometry
from .tickets import ticket_key


def require_integer_labels(image, port):
    if (
        image.GetPixelIDTypeAsString().startswith("vector")
        or pixel_types()[image.GetPixelID()].kind not in "iu"
    ):
        raise ValidationError("Use a scalar integer medical image", port)


def require_matching_medical_ticket(block, name, reference_name):
    if block.parameters["input_alignment"] != "same_ticket":
        return
    a = block.input_payloads[reference_name].get("ticket")
    b = block.input_payloads[name].get("ticket")
    if a is not None and b is not None and ticket_key(a) != ticket_key(b):
        label = name.replace("_", " ").capitalize()
        raise ValidationError(f"{label} and {reference_name} have different tickets", name)


def aligned_medical_input(block, reference, inputs, name, *, reference_name=None):
    native = require_medical(inputs[name])
    reference_name = reference_name or block.payload_reference
    if not same_geometry(reference, native, tolerance=0.0):
        grid = "label" if reference_name == "labels" else "reference"
        raise ValidationError(f"{name.capitalize()} must share the exact {grid} grid", name)
    require_matching_medical_ticket(block, name, reference_name)
    return native
