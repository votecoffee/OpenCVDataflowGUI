"""Bounded scikit-image intensity rescaling with reproducible range receipts."""

import math

import numpy as np

from .active_contours import _color_samples
from .core import Block, Port, Result
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .processing import image_value
from .selection import selection_mask
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .skimage_histogram_match import _check_size, _sample, _volume_array, _volume_selection
from .skimage_regions import INSTALL


def _bounds(low, high, field):
    low, high = float(low), float(high)
    if high < low or not math.isfinite(high - low):
        raise ValidationError("Use ordered intensity endpoints with a finite span", field)
    return low, high


def _range(samples, p, dtype, source_range=None):
    is_input = source_range is None
    key = "input_range" if is_input else "output_range"
    mode = p[key]
    explicit = ("input_low", "input_high") if is_input else ("output_low", "output_high")
    if mode == "explicit":
        low, high = (p[name] for name in explicit)
    elif mode == "percentile":
        with np.errstate(over="ignore", invalid="ignore"):
            low, high = np.percentile(
                samples.astype(np.float64, copy=False),
                [float(p["lower_percentile"]), float(p["upper_percentile"])],
            )
    elif mode == "dtype":
        from skimage.util import dtype_limits

        low, high = dtype_limits(
            np.empty(0, dtype=dtype), clip_negative=not is_input and source_range[0] >= 0
        )
    else:
        low, high = samples.min(), samples.max()
    return _bounds(low, high, key)


def _storage(values, dtype):
    limits = np.iinfo(dtype) if dtype.kind in "iu" else np.finfo(dtype)
    count = int(np.count_nonzero((values < limits.min) | (values > limits.max)))
    clipped = np.clip(values, limits.min, limits.max)
    if dtype.kind in "iu":
        clipped = np.rint(clipped)
    return clipped.astype(dtype, copy=False), count


def _mapping(exposure, values, p, dtype, name):
    input_range = _range(values, p, values.dtype)
    output_range = _range(values, p, dtype, source_range=input_range)
    low, high = input_range
    flat = low == high
    if flat and p["flat_policy"] == "error":
        raise ValidationError(f"The selected intensity range collapses for {name}", "flat_policy")
    if flat and p["flat_policy"] == "preserve":
        mapped = values
    elif flat and p["flat_policy"] == "midpoint":
        bottom, top = output_range
        mapped = np.full(values.shape, bottom + (top - bottom) * 0.5)
    else:
        # Explicit bounds make the working arithmetic independent of storage depth.
        with np.errstate(over="ignore", invalid="ignore"):
            mapped = exposure.rescale_intensity(
                values.astype(np.float64, copy=False), in_range=input_range, out_range=output_range
            )
    if not np.isfinite(mapped).all():
        raise ValidationError("Rescaling exceeds the finite working range")
    encoded, clipped = _storage(mapped, dtype)
    return encoded, {
        "channel": name,
        "input_range": list(input_range),
        "output_range": list(output_range),
        "flat": flat,
        "below_input_range": int(np.count_nonzero(values < low)),
        "above_input_range": int(np.count_nonzero(values > high)),
        "storage_clipped": clipped,
        "stored_range": [float(encoded.min()), float(encoded.max())],
    }


def _rescale(signal, selection, p, channels=()):
    try:
        from skimage import exposure
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    selected = _sample(signal, selection, color=bool(channels))
    if not selected.size:
        raise ValidationError("Select at least one pixel or voxel")
    dtype = signal.dtype if p["output_depth"] == "source" else np.dtype(p["output_depth"])
    if channels and p["channel_mode"] == "per_channel":
        planes = [
            _mapping(exposure, selected[:, index], p, dtype, channel)
            for index, channel in enumerate(channels)
        ]
        encoded = np.column_stack([plane for plane, _ in planes])
        mappings = [mapping for _, mapping in planes]
    else:
        encoded, mapping = _mapping(exposure, selected, p, dtype, "joint" if channels else "scalar")
        mappings = [mapping]
    clipped = 0
    if selection is None:
        output = encoded.reshape(signal.shape)
    else:
        output = np.zeros(signal.shape, dtype=dtype)
        if p["outside_selection"] == "preserve":
            output[~selection], clipped = _storage(signal[~selection], dtype)
        output[selection] = encoded
    return output, {
        "input_range_mode": p["input_range"],
        "output_range_mode": p["output_range"],
        "output_depth": dtype.name,
        "flat_policy": p["flat_policy"],
        "outside_selection": p["outside_selection"],
        "outside_selection_clipped": clipped,
        "selected_samples": len(selected),
        "mappings": mappings,
    }


def _opacity(alpha, dtype):
    if dtype == alpha.dtype:
        return alpha
    values = alpha.astype(np.float64)
    if alpha.dtype.kind in "iu":
        values /= np.iinfo(alpha.dtype).max
    np.clip(values, 0, 1, out=values)
    if dtype.kind in "iu":
        values *= np.iinfo(dtype).max
        np.rint(values, out=values)
    return values.astype(dtype)


class _IntensityRescale(Block):
    category = block_type = "Image processing"
    subtype = "Contrast"
    payload_reference = "image"
    parallel_safe = preview_safe = True
    defaults = {
        "input_range": "image",
        "input_low": 0.0,
        "input_high": 255.0,
        "lower_percentile": 2.0,
        "upper_percentile": 98.0,
        "output_range": "dtype",
        "output_low": 0.0,
        "output_high": 1.0,
        "output_depth": "source",
        "flat_policy": "clip",
        "outside_selection": "preserve",
    }
    parameter_choices = {
        "input_range": ("image", "dtype", "explicit", "percentile"),
        "output_range": ("dtype", "image", "explicit"),
        "output_depth": ("source", "uint8", "uint16", "float32", "float64"),
        "flat_policy": ("clip", "preserve", "midpoint", "error"),
        "outside_selection": ("preserve", "zero"),
    }
    parameter_ranges = {
        "input_low": NumericRange(),
        "input_high": NumericRange(),
        "lower_percentile": NumericRange(0, 100),
        "upper_percentile": NumericRange(0, 100),
        "output_low": NumericRange(),
        "output_high": NumericRange(),
    }
    parameter_help = {
        "input_range": "Use selected extrema, the data type, explicit bounds, or percentiles.",
        "input_low": "Lower input bound in sample units for explicit mode.",
        "input_high": "Upper input bound in sample units for explicit mode.",
        "lower_percentile": "Lower input endpoint when using percentiles.",
        "upper_percentile": "Upper input endpoint when using percentiles.",
        "output_range": "Use the output type, selected input extrema, or explicit bounds.",
        "output_low": "Lower output bound in sample units for explicit mode.",
        "output_high": "Upper output bound in sample units for explicit mode.",
        "output_depth": "Source keeps the original pixel or voxel depth.",
        "flat_policy": "Action when input endpoints coincide. Clip follows scikit-image.",
        "outside_selection": "Preserve unselected intensities in the output depth or zero them.",
    }
    output_help = {
        "image": "Rescaled samples on the source grid.",
        "info": "Effective ranges and clipping counts for each mapping.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        for direction in ("input", "output"):
            if p[f"{direction}_range"] == "explicit":
                _bounds(p[f"{direction}_low"], p[f"{direction}_high"], f"{direction}_range")
        if p["input_range"] == "percentile" and float(p["upper_percentile"]) <= float(
            p["lower_percentile"]
        ):
            raise ValidationError(
                "Upper percentile must exceed lower percentile",
                "lower_percentile",
                "upper_percentile",
            )


class RescaleIntensity(_IntensityRescale):
    type_id, title = "skimage.rescale_intensity", "Rescale image intensity"
    description = "Stretch or compress intensities using effective input and output ranges."
    process_inputs_readonly = True
    inputs = (
        Port("image"),
        Port("mask", required=False, visual_type="mask", required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("image"), Port("info", "data"))
    defaults = {**_IntensityRescale.defaults, "channel_mode": "joint"}
    parameter_choices = {
        **_IntensityRescale.parameter_choices,
        "channel_mode": ("joint", "per_channel"),
    }
    parameter_help = {
        **_IntensityRescale.parameter_help,
        "channel_mode": "Fit one map across all color channels or one map per channel.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A) image. Alpha stays separate from intensity.",
        "mask": "Fit and rescale only nonzero pixels on the source grid.",
        "region": "Source region, intersected with any mask.",
    }

    def process(self, inputs):
        source = inputs["image"]
        _check_size(source.shape[:2])
        values = image_value(source)
        signal = _color_samples(source, values)
        mask = selection_mask(inputs, source)
        selected = None if mask is None else mask != 0
        encoding = image_format(source)
        channels = tuple(encoding[:3].upper()) if signal.ndim == 3 else ()
        output, info = _rescale(signal, selected, self.parameters, channels)
        if encoding in ("bgra", "rgba"):
            output = np.dstack((output, _opacity(values[..., 3], output.dtype)))
        return Result(
            {"image": ImageArray(output, encoding), "info": info},
            message=f"Rescaled {info['selected_samples']:,} pixels",
        )


class RescaleVolumeIntensity(_IntensityRescale):
    type_id, title = "skimage.rescale_intensity_volume", "Rescale volume intensity"
    description = "Rescale scalar 3D intensities on the source physical grid."
    process_inputs_readonly = True
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("info", "data"))
    input_help = {
        "image": "Scalar 3D SimpleITK volume.",
        "mask": "Fit and rescale only nonzero voxels on the source physical grid.",
    }

    def process(self, inputs):
        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        selection = _volume_selection(inputs.get("mask"), source, sitk)
        output, info = _rescale(values, selection, self.parameters)
        image = sitk.GetImageFromArray(output, isVector=False)
        set_information(image, image_metadata(source))
        return Result(
            {"image": MedicalImage(image, self.input_payloads["image"]), "info": info},
            message=f"Rescaled {info['selected_samples']:,} voxels",
        )
