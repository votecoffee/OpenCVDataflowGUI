"""Shared label selection and grid checks for medical measurements."""

import numpy as np

from .parameter_validation import ValidationError
from .simpleitk_image import pixel_types, require_medical, same_geometry
from .tickets import ticket_key

MAX_LABELS = 512
LABEL_MAP_PORTS = ("labels", "labels_b", "labels_c", "labels_d", "labels_e")
_CHUNK = 262_144


def require_integer_labels(image, port):
    if (
        image.GetPixelIDTypeAsString().startswith("vector")
        or pixel_types()[image.GetPixelID()].kind not in "iu"
    ):
        raise ValidationError("Use a scalar integer medical image", port)


def chunks(array):
    for start in range(0, array.size, _CHUNK):
        yield slice(start, start + _CHUNK)


def discover_labels(array, background, mask):
    values = array.reshape(-1)
    ids = set()
    for span in chunks(values):
        chunk = values[span] if mask is None else values[span][mask[span] != 0]
        ids.update(int(v) for v in np.unique(chunk) if int(v) != background)
        check_label_count(ids)
    return ids


def check_label_count(ids):
    if len(ids) > MAX_LABELS:
        raise ValidationError(f"Select at most {MAX_LABELS} label IDs to measure", "label_ids")


def compact_labels(array, ids, mask):
    """Map sparse original IDs to one-based slots in the supplied sorted ID list."""
    values = array.reshape(-1)
    limits = np.iinfo(values.dtype)
    present = [(value, i) for i, value in enumerate(ids, 1) if limits.min <= value <= limits.max]
    compact = np.zeros(values.shape, np.uint16)
    if present:
        keys = np.array([value for value, _ in present], dtype=values.dtype)
        slots = np.array([slot for _, slot in present], dtype=np.uint16)
        for span in chunks(values):
            chunk = values[span]
            index = np.searchsorted(keys, chunk)
            np.minimum(index, len(keys) - 1, out=index)
            included = keys[index] == chunk
            if mask is not None:
                included &= mask[span] != 0
            compact[span][included] = slots[index[included]]
    return compact.reshape(array.shape)


def validate_label_ids(background, ids):
    if type(background) is not int or not -(2**63) <= background < 2**64:
        raise ValidationError("Background must be an integer label ID", "background_label")
    if (
        not isinstance(ids, list)
        or len(ids) > MAX_LABELS
        or any(type(v) is not int or not -(2**63) <= v < 2**64 for v in ids)
        or len(set(ids)) != len(ids)
        or background in ids
    ):
        raise ValidationError(
            f"Use up to {MAX_LABELS} distinct nonbackground integer IDs", "label_ids"
        )


def validate_label_settings(p):
    validate_label_ids(p["background_label"], p["label_ids"])
    unit = p["length_unit"]
    if not isinstance(unit, str) or not unit.strip() or len(unit) > 64:
        raise ValidationError("Enter a length unit of up to 64 characters", "length_unit")


def aligned_medical_input(block, reference, inputs, name, *, reference_name=None):
    native = require_medical(inputs[name])
    reference_name = reference_name or block.payload_reference
    if not same_geometry(reference, native, tolerance=0.0):
        grid = "label" if reference_name == "labels" else "reference"
        raise ValidationError(f"{name.capitalize()} must share the exact {grid} grid", name)
    require_matching_medical_ticket(block, name, reference_name)
    return native


def require_matching_medical_ticket(block, name, reference_name):
    if block.parameters["input_alignment"] != "same_ticket":
        return
    a = block.input_payloads[reference_name].get("ticket")
    b = block.input_payloads[name].get("ticket")
    if a is not None and b is not None and ticket_key(a) != ticket_key(b):
        label = name.replace("_", " ").capitalize()
        raise ValidationError(f"{label} and {reference_name} have different tickets", name)


def aligned_label_maps(sitk, block, inputs):
    """Return the first native label map and read-only sample views in connector order."""
    reference = require_medical(inputs["labels"])
    require_integer_labels(reference, "labels")
    arrays = {"labels": sitk.GetArrayViewFromImage(reference)}
    for name in LABEL_MAP_PORTS[1:]:
        if name in inputs:
            native = aligned_medical_input(block, reference, inputs, name)
            require_integer_labels(native, name)
            arrays[name] = sitk.GetArrayViewFromImage(native)
    return reference, arrays


def require_label_fit(samples, dtype, name):
    if not np.can_cast(samples.dtype, dtype):
        limits = np.iinfo(dtype)
        if int(samples.min()) < limits.min or int(samples.max()) > limits.max:
            raise ValidationError("Labels must fit the first map's pixel type", name)
