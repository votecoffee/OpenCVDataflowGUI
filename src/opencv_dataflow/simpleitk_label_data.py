"""Label selection and compact storage for medical measurements."""

import numpy as np

from .parameter_validation import ValidationError
from .simpleitk_label_inputs import chunks

MAX_LABELS = 512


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
