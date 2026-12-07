"""Apply a spatial mask without converting medical sample types."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)
from .simpleitk_label_data import aligned_medical_input, require_integer_labels


def _typed_fill(values, dtype, components):
    if len(values) not in (1, components):
        raise ValidationError("Use one fill value or one per image component", "outside_values")
    integer = dtype.kind in "iu"
    limits = np.iinfo(dtype) if integer else np.finfo(dtype)
    low, high = limits.min, limits.max
    if not integer:
        low, high = float(low), float(high)
    for sample in values:
        if integer and type(sample) is float and not sample.is_integer():
            raise ValidationError("Integer images need whole fill values", "outside_values")
        if not low <= (int(sample) if integer else sample) <= high:
            raise ValidationError("Fill values must fit the image pixel type", "outside_values")
    # Convert integral floats separately so mixed integers and floats cannot round UInt64 first.
    typed = [int(sample) for sample in values] if integer else values
    return np.asarray(typed, dtype=dtype)


class MedicalApplyMask(Block):
    type_id, title = "sitk.apply_mask", "Apply medical mask"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Keep selected samples and fill the rest on the original medical grid."
    inputs = (Port("image", "sitk"), Port("mask", "sitk"))
    outputs = (
        Port("image", "sitk"),
        Port("mask", "sitk"),
        Port("count", "integer"),
        Port("info", "data"),
    )
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "mask_rule": "nonzero",
        "mask_value": 0,
        "outside_values": [0],
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "mask_rule": ("nonzero", "zero", "equals", "not_equals"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_help = {
        "mask_rule": "Keep samples where the mask satisfies the selected rule.",
        "mask_value": "Exact integer ID used by Equals and Not equals.",
        "outside_values": "Fill outside the mask with one value or one per image component.",
        "input_alignment": "Match the grids. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "image": "Scalar or vector 2D or 3D medical image.",
        "mask": "Scalar integer mask or label map on the same physical grid.",
    }
    output_help = {
        "image": "Original pixel type with unselected samples filled.",
        "mask": "Applied UInt8 mask with one per retained sample.",
        "count": "Number of retained samples.",
        "info": "Mask rule and retained and replaced sample counts.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        label, values = p["mask_value"], p["outside_values"]
        if type(label) is not int or not -(2**63) <= label < 2**64:
            raise ValidationError("Use an integer mask label ID", "mask_value")
        if (
            not isinstance(values, list)
            or not 1 <= len(values) <= 16
            or any(type(value) not in (int, float) for value in values)
            or any(type(value) is float and not math.isfinite(value) for value in values)
        ):
            raise ValidationError("Enter a list of one to sixteen finite numbers", "outside_values")

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        image = require_medical(inputs["image"])
        native_mask = aligned_medical_input(self, image, inputs, "mask")
        require_integer_labels(native_mask, "mask")
        labels = sitk.GetArrayViewFromImage(native_mask)
        rule, target = p["mask_rule"], p["mask_value"]
        if rule in ("nonzero", "zero"):
            target = 0
        limits = np.iinfo(labels.dtype)
        if not limits.min <= target <= limits.max:
            raise ValidationError("Mask value must fit the mask pixel type", "mask_value")
        retained = labels != target if rule in ("nonzero", "not_equals") else labels == target

        values = sitk.GetArrayViewFromImage(image)
        is_vector = image.GetPixelIDTypeAsString().startswith("vector")
        if is_vector and values.ndim == image.GetDimension():
            values = values[..., None]
        fill = _typed_fill(p["outside_values"], values.dtype, image.GetNumberOfComponentsPerPixel())
        output = np.empty_like(values)
        output[...] = fill
        np.copyto(output, values, where=retained[..., None] if is_vector else retained)
        grid = image_metadata(image)
        outputs = {}
        binary = retained.astype(np.uint8)
        for name, pixels, vector in (("image", output, is_vector), ("mask", binary, False)):
            native = sitk.GetImageFromArray(pixels, isVector=vector)
            set_information(native, grid)
            outputs[name] = MedicalImage(native, self.input_payloads["image"])
        count = int(np.count_nonzero(retained))
        outputs.update(
            count=count,
            info={
                "mask_rule": rule,
                "mask_value": target,
                "outside_values": fill.tolist(),
                "retained_samples": count,
                "replaced_samples": retained.size - count,
            },
        )
        return Result(
            outputs,
            payloads={"count": {}, "info": {}},
            message=f"Retained {count} of {retained.size} samples",
        )
