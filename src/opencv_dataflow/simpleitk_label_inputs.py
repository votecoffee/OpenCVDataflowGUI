"""Shared input and array checks for medical label fusion."""

import numpy as np

from .parameter_validation import ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_image import require_medical

LABEL_MAP_PORTS = ("labels", "labels_b", "labels_c", "labels_d", "labels_e")
_CHUNK = 262_144


def chunks(array):
    for start in range(0, array.size, _CHUNK):
        yield slice(start, start + _CHUNK)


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
