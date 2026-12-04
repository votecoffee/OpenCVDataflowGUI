"""Native histogram matching for images and scalar SimpleITK volumes."""

from math import prod

import numpy as np

from .active_contours import _color_samples
from .core import Block, Port, Result
from .images import ImageArray, image_format
from .parameter_validation import ValidationError
from .processing import image_value
from .selection import selection_mask
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    same_geometry,
    set_information,
    sitk_module,
)
from .skimage_regions import INSTALL

_MAX_SAMPLES = 2_097_152
_MAX_AXIS = 16_384


def _check_size(shape):
    if min(shape) < 1 or max(shape) > _MAX_AXIS or prod(shape) > _MAX_SAMPLES:
        raise ValidationError(
            f"Use up to {_MAX_SAMPLES:,} pixels or voxels and {_MAX_AXIS:,} per axis"
        )


def _sample(values, active, color=False):
    if active is not None:
        return values[active]
    return values.reshape(-1, 3) if color else values.ravel()


def _reference_in_source_units(samples, reference, policy):
    target = reference.astype(np.float64, copy=False)
    if policy == "raw":
        return target
    for values in (samples, reference):
        if values.dtype.kind == "i":
            raise ValidationError("Use raw matching for signed integer intensities", "range_policy")
        if values.dtype.kind == "f" and (values.min() < 0 or values.max() > 1):
            raise ValidationError("Depth scaling requires float samples in [0, 1]", "range_policy")
    source_scale = np.iinfo(samples.dtype).max if samples.dtype.kind == "u" else 1.0
    reference_scale = np.iinfo(reference.dtype).max if reference.dtype.kind == "u" else 1.0
    return target * (source_scale / reference_scale)


def _native_match(samples, reference, *, channel_axis=None):
    try:
        from skimage.exposure import match_histograms
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    # Float working arrays also avoid the native uint bincount path for mixed dtypes.
    with np.errstate(over="ignore", invalid="ignore"):
        return match_histograms(
            samples.astype(np.float64, copy=False), reference, channel_axis=channel_axis
        )


def _luma(values, bgr):
    if values.ndim == 1:
        return values.astype(np.float64, copy=False)
    weights = (0.114, 0.587, 0.299) if bgr else (0.299, 0.587, 0.114)
    return np.einsum("nc,c->n", values, weights)


def _fit(source, reference, p, *, channel_mode="scalar", source_bgr=False, reference_bgr=False):
    if not source.size or not reference.size:
        raise ValidationError("Select at least one sample and one reference pixel or voxel")
    target = _reference_in_source_units(source, reference, p["range_policy"])
    if channel_mode == "luminance":
        luma = _luma(source, source_bgr)
        matched_luma = _native_match(luma, _luma(target, reference_bgr))
        if source.ndim == 1:
            return matched_luma
        # Add a common brightness change so RGB channel differences survive before clipping.
        with np.errstate(over="ignore", invalid="ignore"):
            return source + (matched_luma - luma)[:, None]
    if channel_mode == "per_channel":
        if source_bgr != reference_bgr:
            target = target[:, ::-1]
        return _native_match(source, target, channel_axis=-1)
    return _native_match(source, target)


def _write_match(source, fitted, selection, channel_mode, p):
    if not np.isfinite(fitted).all():
        raise ValidationError("Matching exceeds the working intensity range")
    dtype = source.dtype if p["output_depth"] == "source" else np.dtype(np.float64)
    limits = np.iinfo(dtype) if dtype.kind in "iu" else np.finfo(dtype)
    low, high = limits.min, limits.max
    if dtype.kind == "f" and p["range_policy"] == "dtype_scaled" and p["output_depth"] == "source":
        low, high = 0.0, 1.0
    clipped = int(np.count_nonzero((fitted < low) | (fitted > high)))
    fitted = np.clip(fitted, low, high)
    if dtype.kind in "iu":
        fitted = np.rint(fitted)
    fitted = fitted.astype(dtype, copy=False)
    output = np.array(source, dtype=dtype, copy=True)
    plane = output[..., :3] if channel_mode != "scalar" and output.ndim == 3 else output
    if selection is None:
        plane[...] = fitted.reshape(plane.shape)
    else:
        plane[selection] = fitted
    return output, {
        "output_depth": dtype.name,
        "output_minimum": float(fitted.min()),
        "output_maximum": float(fitted.max()),
        "clipped_values": clipped,
    }


class _HistogramMatch(Block):
    category = block_type = "Image processing"
    subtype = "Contrast"
    payload_reference = "image"
    parallel_safe = preview_safe = True
    defaults = {"range_policy": "raw", "output_depth": "source"}
    parameter_choices = {
        "range_policy": ("raw", "dtype_scaled"),
        "output_depth": ("source", "float64"),
    }
    parameter_help = {
        "range_policy": "Raw uses reference sample values. Depth scaled maps unsigned and unit "
        "float ranges to the source scale.",
        "output_depth": "Source rounds integer results and clips to the source depth. "
        "Float64 keeps fractional values in the working units.",
    }
    output_help = {
        "image": "Matched samples on the source grid.",
        "info": "Sample counts, matching policy, output range and clipped component count.",
    }

    def _result(self, output, stats, source, reference, channel_mode):
        info = {
            **stats,
            "channel_mode": channel_mode,
            "range_policy": self.parameters["range_policy"],
            "source_samples": len(source),
            "reference_samples": len(reference),
        }
        return Result(
            {"image": output, "info": info},
            message=f"Matched {len(source):,} samples to {len(reference):,} reference samples",
        )


class HistogramMatch(_HistogramMatch):
    type_id, title = "skimage.match_histograms", "Match image histogram"
    description = "Map image intensities to the distribution of a reference image."
    process_inputs_readonly = True
    inputs = (
        Port("image"),
        Port("reference"),
        Port("mask", required=False, visual_type="mask", required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
        Port("reference_mask", required=False, visual_type="mask", required_when_connected=True),
        Port("reference_region", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("image"), Port("info", "data"))
    defaults = {**_HistogramMatch.defaults, "channel_mode": "per_channel"}
    parameter_choices = {
        **_HistogramMatch.parameter_choices,
        "channel_mode": ("per_channel", "luminance"),
    }
    parameter_help = {
        **_HistogramMatch.parameter_help,
        "channel_mode": "Match channels independently or apply one shared luminance adjustment.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A) source. Retains its channel order and alpha.",
        "reference": "Reference image of any size. Luminance mode accepts gray/color pairs.",
        "mask": "Fit and update only the selected source pixels.",
        "region": "Source region, intersected with the mask.",
        "reference_mask": "Fit only from these pixels on the reference grid.",
        "reference_region": "Reference region, intersected with the reference mask.",
    }

    def process(self, inputs):
        image, reference_image = inputs["image"], inputs["reference"]
        for value in (image, reference_image):
            _check_size(value.shape[:2])
        pixels, reference_pixels = map(image_value, (image, reference_image))
        source = _color_samples(image, pixels)
        reference = _color_samples(reference_image, reference_pixels)
        p = self.parameters
        mode = p["channel_mode"] if source.ndim == 3 or reference.ndim == 3 else "scalar"
        if mode == "per_channel" and source.ndim != reference.ndim:
            raise ValidationError("Per-channel matching requires two grayscale or two color images")
        mask = selection_mask(inputs, image)
        ref_scope = {"image": reference_image}
        for key in ("mask", "region"):
            if f"reference_{key}" in inputs:
                ref_scope[key] = inputs[f"reference_{key}"]
        ref_mask = selection_mask(ref_scope, reference_image)
        selection = mask != 0 if mask is not None else None
        ref_selection = ref_mask != 0 if ref_mask is not None else None
        samples = _sample(source, selection, color=source.ndim == 3)
        target = _sample(reference, ref_selection, color=reference.ndim == 3)
        fitted = _fit(
            samples,
            target,
            p,
            channel_mode=mode,
            source_bgr=image_format(image).startswith("bgr"),
            reference_bgr=image_format(reference_image).startswith("bgr"),
        )
        output, stats = _write_match(pixels, fitted, selection, mode, p)
        return self._result(ImageArray(output, image_format(image)), stats, samples, target, mode)


def _volume_array(value, sitk):
    native = require_medical(value)
    if (
        native.GetDimension() != 3
        or native.GetNumberOfComponentsPerPixel() != 1
        or "vector" in native.GetPixelIDTypeAsString().lower()
    ):
        raise ValidationError("Use a scalar 3D SimpleITK volume")
    _check_size(native.GetSize())
    values = sitk.GetArrayViewFromImage(native)
    if values.dtype.kind in "iu" and values.dtype.itemsize > 4:
        raise ValidationError("Convert 64-bit integers to float64 or a smaller integer depth")
    if not np.isfinite(values).all():
        raise ValidationError("Volume samples must be finite")
    return native, values


def _volume_selection(value, native, sitk):
    if value is None:
        return None
    mask, samples = _volume_array(value, sitk)
    if not same_geometry(mask, native):
        raise ValidationError("A volume mask must share the physical grid of its input volume")
    return samples != 0


class VolumeHistogramMatch(_HistogramMatch):
    type_id, title = "skimage.match_histograms_volume", "Match volume histogram"
    description = "Match scalar voxel intensities while preserving source volume geometry."
    process_inputs_readonly = True
    inputs = (
        Port("image", "sitk"),
        Port("reference", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
        Port("reference_mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("info", "data"))
    input_help = {
        "image": "Scalar 3D SimpleITK source volume.",
        "reference": "Scalar 3D reference volume. It can use a different physical grid.",
        "mask": "Fit and update only nonzero voxels on the source physical grid.",
        "reference_mask": "Fit only from nonzero voxels on the reference physical grid.",
    }

    def process(self, inputs):
        sitk = sitk_module()
        native, values = _volume_array(inputs["image"], sitk)
        ref_native, ref_values = _volume_array(inputs["reference"], sitk)
        selection = _volume_selection(inputs.get("mask"), native, sitk)
        ref_selection = _volume_selection(inputs.get("reference_mask"), ref_native, sitk)
        samples, target = _sample(values, selection), _sample(ref_values, ref_selection)
        fitted = _fit(samples, target, self.parameters)
        output, stats = _write_match(values, fitted, selection, "scalar", self.parameters)
        matched = sitk.GetImageFromArray(output, isVector=False)
        set_information(matched, image_metadata(native))
        result = MedicalImage(matched, self.input_payloads["image"])
        return self._result(result, stats, samples, target, "scalar")
