"""Native multi-threshold Otsu labeling with optional histogram selection."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)
from .simpleitk_label_inputs import chunks

_MAX_PARTITIONS = 20_000_000
_MAX_SPAN = float(np.finfo(np.float32).max)


def _validate_samples(samples, *, histogram=True):
    low, high = samples.min(), samples.max()
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValidationError("Multi-Otsu needs finite samples", "image")
    if samples.dtype.kind in "iu" and (int(low) < -(2**53) or int(high) > 2**53):
        raise ValidationError("Use integer sample values within ±2^53", "image")
    if histogram and float(high) - float(low) > _MAX_SPAN:
        raise ValidationError("Intensity span exceeds the range of the native histogram", "image")


class MedicalMultiOtsu(Block):
    type_id, title = "sitk.multi_otsu", "Medical Multi-Otsu threshold"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Split a scalar medical image into multiple intensity classes."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("thresholds", "data"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "threshold_count": 2,
        "bins": 128,
        "label_offset": 1,
        "return_bin_midpoint": False,
        "valley_emphasis": False,
        "mask_output": True,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {"input_alignment": ("same_ticket", "physical_grid")}
    parameter_ranges = {
        "threshold_count": NumericRange(1, 255, whole=True),
        "bins": NumericRange(2, 4096, whole=True),
        "label_offset": NumericRange(0, 254, whole=True),
    }
    parameter_help = {
        "threshold_count": "Number of cuts. The output has one more class than cuts.",
        "bins": "Histogram resolution. Large combinations of cuts and bins exceed the work limit.",
        "label_offset": "Label of the lowest intensity class. Use 1 or above for clipped output.",
        "return_bin_midpoint": "Emit and apply bin midpoints instead of upper bin edges.",
        "valley_emphasis": "Favor cuts through lower-frequency histogram bins.",
        "mask_output": "With a wired mask, set unselected samples to background label zero.",
        "input_alignment": "Match the grids. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "image": "Scalar 2D or 3D image.",
        "mask": "Optional same-grid integer mask. Nonzero samples fit the histogram.",
    }
    output_help = {
        "image": "UInt8 class labels on the source grid.",
        "thresholds": "Ordered thresholds in source intensity units.",
        "info": "Histogram sample count, classified sample count and per-class output counts.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        for name in ("return_bin_midpoint", "valley_emphasis", "mask_output"):
            if type(p[name]) is not bool:
                raise ValidationError("Use a checkbox value", name)
        cuts, bins = int(p["threshold_count"]), int(p["bins"])
        if cuts >= bins:
            raise ValidationError(
                "Use fewer thresholds than histogram bins", "threshold_count", "bins"
            )
        if cuts + int(p["label_offset"]) > 255:
            raise ValidationError(
                "The final class label must fit in UInt8", "threshold_count", "label_offset"
            )
        if math.comb(bins - 1, cuts) > _MAX_PARTITIONS:
            raise ValidationError(
                "Multi-Otsu work limit exceeded; reduce histogram bins or thresholds",
                "threshold_count",
                "bins",
            )

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        image = require_medical(inputs["image"])
        if image.GetPixelIDTypeAsString().startswith("vector"):
            raise ValidationError("Use a scalar medical image", "image")
        values = sitk.GetArrayViewFromImage(image)
        offset, cuts = int(p["label_offset"]), int(p["threshold_count"])
        selected, fit_image, fit_values = None, image, values
        clip = "mask" in inputs and p["mask_output"]
        if "mask" in inputs:
            mask = aligned_medical_input(self, image, inputs, "mask")
            require_integer_labels(mask, "mask")
            if clip and offset == 0:
                raise ValidationError(
                    "Use a positive label offset to reserve zero for background", "label_offset"
                )
            selected = sitk.GetArrayViewFromImage(mask) != 0
            fit_values = values[selected]
            if not fit_values.size:
                raise ValidationError("Mask selects no samples for Multi-Otsu", "mask")
            if not clip:
                _validate_samples(values, histogram=False)
            fit_image = sitk.GetImageFromArray(fit_values.reshape(1, -1))
        _validate_samples(fit_values)

        operator = sitk.OtsuMultipleThresholdsImageFilter()
        operator.SetNumberOfThresholds(cuts)
        operator.SetNumberOfHistogramBins(int(p["bins"]))
        operator.SetLabelOffset(offset)
        operator.SetReturnBinMidpoint(p["return_bin_midpoint"])
        operator.SetValleyEmphasis(p["valley_emphasis"])
        labeled = operator.Execute(fit_image)
        thresholds = list(operator.GetThresholds())
        if not all(math.isfinite(t) for t in thresholds):
            raise ValidationError("Native Multi-Otsu returned a nonfinite threshold", "image")
        if selected is None:
            output = labeled
            labels = sitk.GetArrayViewFromImage(output)
        elif clip:
            labels = np.zeros(values.shape, np.uint8)
            labels[selected] = sitk.GetArrayViewFromImage(labeled).ravel()
            output = sitk.GetImageFromArray(labels)
        else:
            labels = np.empty(values.shape, np.uint8)
            pixels, flat = values.reshape(-1), labels.reshape(-1)
            for span in chunks(flat):
                # Equality belongs to the lower class, as in ITK ThresholdLabeler.
                flat[span] = np.searchsorted(thresholds, pixels[span], side="left") + offset
            output = sitk.GetImageFromArray(labels)
        counts = np.zeros(256, np.int64)
        flat = labels.reshape(-1)
        for span in chunks(flat):
            counts += np.bincount(flat[span], minlength=256)
        info = {
            "histogram_samples": int(fit_values.size),
            "classified_samples": int(fit_values.size if clip else values.size),
            "mask_output": bool(clip),
            "classes": [
                {"label": label, "count": int(counts[label])}
                for label in range(offset, offset + cuts + 1)
            ],
        }
        set_information(output, image_metadata(image))
        return Result(
            {
                "image": MedicalImage(output, self.input_payloads["image"]),
                "thresholds": thresholds,
                "info": info,
            },
            payloads={"thresholds": {}, "info": {}},
            message=f"Fit {cuts} thresholds from {fit_values.size} samples",
        )
