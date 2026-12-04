"""Spatial phase unwrapping on image grids and calibrated scalar volumes."""

import math
from threading import Lock

import numpy as np

from .core import Block, Port, Result
from .images import ImageArray, image_format
from .parameter_validation import ValidationError
from .phase_unwrap import _phase_graphic
from .processing import image_value
from .selection import selection_mask
from .simpleitk_image import MedicalImage, require_medical, same_geometry, sitk_module
from .skimage_restoration import _restoration_module
from .tickets import ticket_key

_PHASE_DEPTHS = (np.float32, np.float64)
_NATIVE_RNG_LOCK = Lock()


def _scalar_volume(value, sitk):
    image = require_medical(value)
    if (
        image.GetDimension() != 3
        or image.GetNumberOfComponentsPerPixel() != 1
        or "vector" in image.GetPixelIDTypeAsString().lower()
        or min(image.GetSize()) < 2
        or math.prod(image.GetSize()) > 250_000
    ):
        raise ValidationError(
            "Use a scalar volume with axes of at least 2 and up to 250,000 voxels"
        )
    return image, sitk.GetArrayViewFromImage(image)


class _UnwrapPhase(Block):
    category = block_type = "Image processing"
    subtype = "Restoration"
    payload_reference = "wrapped_phase"
    flow_primary = ("unwrapped_phase",)
    defaults = {"wrap_x": False, "wrap_y": False}
    parameter_help = {
        "wrap_x": "Treat the left and right edges as adjacent on the X axis.",
        "wrap_y": "Treat the first and last rows as adjacent on the Y axis.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        for name in self.defaults:
            if name.startswith("wrap_") and type(p[name]) is not bool:
                raise ValidationError("Wrap-around must be on or off", name)

    def _unwrap(self, values, selection):
        tickets = {ticket_key(p["ticket"]) for p in self.input_payloads.values() if "ticket" in p}
        if len(tickets) > 1:
            raise ValidationError("Phase inputs must refer to the same ticket")
        if values.dtype not in _PHASE_DEPTHS:
            raise ValidationError("Wrapped phase must use float32 or float64 radians")
        eligible = np.isfinite(values)
        if selection is not None:
            eligible &= selection
        count = int(eligible.sum())
        axes = "xyz"[: values.ndim]
        wrap = tuple(self.parameters[f"wrap_{axis}"] for axis in reversed(axes))
        supported = values[eligible]
        if np.any(np.abs(supported) > values.dtype.type(math.pi)):
            raise ValidationError("Valid wrapped phase must be in radians within [-π, π]")

        if count:
            # Cython's native buffer requires writable contiguous float64, including dense volumes.
            work = np.zeros(values.shape, dtype=np.float64)
            work[eligible] = supported
            signal = work if count == values.size else np.ma.array(work, mask=~eligible)
            unwrap_phase = _restoration_module().unwrap_phase
            # In 0.26 the native wrappers reset the shared C RNG only when rng is None.
            with _NATIVE_RNG_LOCK:
                solved = unwrap_phase(signal, wrap_around=wrap, rng=None)
            phase = np.ma.filled(solved, np.nan)
            if not np.isfinite(phase[eligible]).all():
                raise ValidationError("Native phase unwrapping returned nonfinite valid results")
        else:
            phase = np.full(values.shape, np.nan)

        info = {
            "units": "rad",
            "reference": "relative",
            "wrap_axes": [axis for axis in axes if self.parameters[f"wrap_{axis}"]],
            "valid_samples": count,
            "total_samples": values.size,
        }
        return phase, eligible, info

    def _result(self, phase, mask, info):
        count = info["valid_samples"]
        return Result(
            {"unwrapped_phase": phase, "valid_mask": mask, "info": info},
            passed=bool(count),
            fail_reasons=[]
            if count
            else [{"code": "phase_unwrap_no_phase_support", "message": "No valid phase samples"}],
            message=f"{count}/{info['total_samples']} valid phase samples",
        )


class SkimageUnwrapPhase(_UnwrapPhase):
    type_id, title = "skimage.unwrap_phase", "Unwrap phase (scikit-image)"
    preview_safe = parallel_safe = process_inputs_readonly = True
    inputs = (
        Port("wrapped_phase"),
        Port("mask", required=False, required_when_connected=True, visual_type="mask"),
        Port("region", "data", required=False, required_when_connected=True, visual_type="region"),
    )
    outputs = (
        Port("unwrapped_phase"),
        Port("valid_mask", visual_type="mask"),
        Port("info", "data"),
    )
    defaults = {**_UnwrapPhase.defaults, "mask_alignment": "same_frame"}
    parameter_choices = {"mask_alignment": ("same_frame", "pixel_grid")}
    parameter_help = {
        **_UnwrapPhase.parameter_help,
        "mask_alignment": "Use pixel grid for an independently loaded mask on an aligned grid.",
    }
    input_help = {
        "wrapped_phase": "Monochrome float radians within [-π, π]. Nonfinite pixels are excluded.",
        "mask": "Nonzero uint8 pixels identify valid phase samples.",
        "region": "Optional region intersected with the mask.",
    }

    def process(self, inputs):
        source = inputs["wrapped_phase"]
        values = image_value(source, depths=_PHASE_DEPTHS, require_finite=False)
        if (
            values.ndim != 2
            or image_format(source) != "gray"
            or min(values.shape) < 2
            or values.size > 1_048_576
        ):
            raise ValidationError(
                "Use a monochrome phase image of at least 2×2 and up to 1,048,576 pixels"
            )
        mask = selection_mask(
            inputs, source, match_mask_frame=self.parameters["mask_alignment"] == "same_frame"
        )
        phase, valid, info = self._unwrap(values, None if mask is None else mask != 0)
        result = self._result(
            ImageArray(phase, "gray"), ImageArray(valid.astype(np.uint8) * 255, "gray"), info
        )
        if self.capture_graphics and info["valid_samples"]:
            supported = phase[valid]
            result.graphics["Unwrapped phase"] = _phase_graphic(
                phase, valid, float(supported.min()), float(supported.max())
            )
        return result


class SkimageUnwrapPhaseVolume(_UnwrapPhase):
    type_id, title = "skimage.unwrap_phase_volume", "Unwrap phase on volumes"
    preview_safe = parallel_safe = process_inputs_readonly = True
    inputs = (
        Port("wrapped_phase", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("unwrapped_phase", "sitk"), Port("valid_mask", "sitk"), Port("info", "data"))
    defaults = {**_UnwrapPhase.defaults, "wrap_z": False}
    parameter_help = {
        **_UnwrapPhase.parameter_help,
        "wrap_z": "Treat the first and last slices as adjacent on the Z axis.",
    }
    input_help = {
        "wrapped_phase": "Scalar SimpleITK volume in float radians. Nonfinite voxels are excluded.",
        "mask": "Nonzero voxels of a finite scalar mask on the same physical grid.",
    }

    def process(self, inputs):
        sitk = sitk_module()
        source, values = _scalar_volume(inputs["wrapped_phase"], sitk)
        selection = None
        if "mask" in inputs:
            mask, samples = _scalar_volume(inputs["mask"], sitk)
            if not same_geometry(source, mask) or not np.isfinite(samples).all():
                raise ValidationError("Use a finite mask on the same physical grid as the phase")
            selection = samples != 0

        phase, valid, info = self._unwrap(values, selection)
        unwrapped = sitk.GetImageFromArray(phase)
        validity = sitk.GetImageFromArray(valid.astype(np.uint8) * 255)
        unwrapped.CopyInformation(source)
        validity.CopyInformation(source)
        return self._result(MedicalImage(unwrapped), MedicalImage(validity), info)
