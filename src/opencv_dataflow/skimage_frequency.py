"""Farid gradients, Butterworth filters and FFT windows on 2D image grids."""

import numpy as np

from .active_contours import _color_samples, _image_samples, _luminance
from .core import Block, Port, Result
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .selection import SELECTION_INPUTS, RegionalOperation, selection_mask
from .skimage_regions import INSTALL

_MAX_AXIS = 8192
_MAX_PIXELS = 2_100_000
_WINDOWS = (
    "hann",
    "hamming",
    "blackman",
    "blackmanharris",
    "nuttall",
    "flattop",
    "bartlett",
    "triang",
    "cosine",
    "lanczos",
    "boxcar",
    "kaiser",
    "tukey",
    "gaussian",
)
_INTERPOLATION = {"nearest": 0, "linear": 1, "cubic": 3}
_AXES = {"magnitude": None, "x": 1, "y": 0}


def _filters():
    try:
        from skimage import filters
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return filters


class FaridGradient(Block):
    type_id, title = "skimage.farid", "Farid gradient"
    category = block_type = "Image processing"
    subtype = "Edges"
    inputs, outputs = SELECTION_INPUTS, (Port("image"),)
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    defaults = {"axis": "magnitude", "border": "reflect", "border_value": 0.0}
    parameter_choices = {
        "axis": tuple(_AXES),
        "border": ("reflect", "constant", "nearest", "mirror", "wrap"),
    }
    parameter_ranges = {"border_value": NumericRange(-1e12, 1e12)}
    parameter_help = {
        "axis": "Magnitude is the native RMS of X and Y. Choose X or Y for a signed derivative.",
        "border": "How the filter samples beyond the image boundary.",
        "border_value": "Intensity outside the frame in constant border mode.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A) intensity image. Color is converted to luminance.",
        "mask": "Use the native eroded output selection. Neighborhoods use the full image.",
        "region": "Intersect the optional region with the mask before applying native selection.",
    }

    def process(self, inputs):
        source = inputs["image"]
        p = self.parameters
        samples = _image_samples(source)
        gray = _luminance(source, _color_samples(source, samples)).astype(np.float64, copy=False)
        mask = selection_mask(inputs, source)
        output = _filters().farid(
            gray,
            mask=None if mask is None else mask != 0,
            axis=_AXES[p["axis"]],
            mode=p["border"],
            cval=float(p["border_value"]),
        )
        return Result({"image": ImageArray(output, "gray")})


class ButterworthFilter(RegionalOperation, Block):
    type_id, title = "skimage.butterworth", "Butterworth frequency filter"
    category = block_type = "Image processing"
    subtype = "Spectral"
    outputs = (Port("image"),)
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    defaults = {
        "mode": "low_pass",
        "cutoff": 0.08,
        "upper_cutoff": 0.2,
        "order": 2.0,
        "squared": True,
        "padding": 0,
    }
    parameter_choices = {"mode": ("low_pass", "high_pass", "band_pass")}
    parameter_ranges = {
        "cutoff": NumericRange(1e-5, 0.5),
        "upper_cutoff": NumericRange(1e-5, 0.5),
        "order": NumericRange(0.1, 32),
        "padding": NumericRange(0, 128, whole=True),
    }
    parameter_help = {
        "cutoff": "Cutoff in cycles per pixel. This is the lower cutoff in band-pass mode.",
        "upper_cutoff": "Upper cutoff in cycles per pixel for band-pass mode.",
        "order": "Higher orders sharpen the transition around the cutoff.",
        "squared": "Use the square of the traditional Butterworth gain.",
        "padding": "Replicate this many pixels at each spatial border before filtering.",
    }
    input_help = {
        "image": "Filter grayscale or RGB/BGR in source intensity units. Preserve alpha.",
        "mask": "Limit output writes. The FFT uses the full image.",
        "region": "Limit output writes to the region and any wired mask.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["mode"] == "band_pass" and float(p["upper_cutoff"]) <= float(p["cutoff"]):
            raise ValidationError(
                "Upper cutoff must exceed cutoff in band-pass mode", "upper_cutoff"
            )

    def _plane(self, filters, source, bands, padding):
        p = self.parameters
        height, width = source.shape
        working = source.astype(np.float64, copy=False)
        if padding:
            working = np.pad(working, padding, mode="edge")
        for frequency, high_pass in bands:
            working = filters.butterworth(
                working,
                cutoff_frequency_ratio=frequency,
                high_pass=high_pass,
                order=float(p["order"]),
                squared_butterworth=p["squared"],
            )
        return working[padding : padding + height, padding : padding + width]

    def process(self, inputs):
        source = inputs["image"]
        samples = _image_samples(source)
        color = _color_samples(source, samples)
        p = self.parameters
        padding = int(p["padding"])
        height, width = samples.shape[:2]
        if (height + 2 * padding) * (width + 2 * padding) > 3_000_000:
            raise ValidationError(
                "The padded filter grid can have up to 3 million pixels", "padding"
            )
        filters = _filters()
        mode = p["mode"]
        cutoff = float(p["cutoff"])
        bands = {
            "low_pass": ((cutoff, False),),
            "high_pass": ((cutoff, True),),
            "band_pass": ((cutoff, True), (float(p["upper_cutoff"]), False)),
        }[mode]
        if color.ndim == 2:
            output = self._plane(filters, color, bands, padding)
        else:
            output = np.empty(samples.shape, dtype=np.float64)
            for channel in range(3):
                output[..., channel] = self._plane(filters, color[..., channel], bands, padding)
            if samples.shape[2] == 4:
                output[..., 3] = samples[..., 3]
        return Result({"image": ImageArray(output, image_format(source))})


class FFTWindow(Block):
    type_id, title = "skimage.window", "FFT window"
    category = block_type = "Image processing"
    subtype = "Spectral"
    inputs = (Port("image", required=False, required_when_connected=True),)
    outputs = (Port("window"), Port("image", required=False), Port("coherent_gain", "number"))
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    defaults = {
        "window": "hann",
        "axes": "radial",
        "width": 640,
        "height": 480,
        "interpolation": "linear",
        "kaiser_beta": 8.0,
        "tukey_alpha": 0.5,
        "gaussian_std": 8.0,
    }
    parameter_choices = {
        "window": _WINDOWS,
        "axes": ("radial", "separable", "x", "y"),
        "interpolation": tuple(_INTERPOLATION),
    }
    parameter_ranges = {
        "width": NumericRange(3, _MAX_AXIS, whole=True),
        "height": NumericRange(3, _MAX_AXIS, whole=True),
        "kaiser_beta": NumericRange(0, 40),
        "tukey_alpha": NumericRange(0, 1),
        "gaussian_std": NumericRange(0.1, _MAX_AXIS),
    }
    parameter_help = {
        "axes": "Radial uses the native 2D window. Separable tapers both axes independently.",
        "width": "Coefficient width when the image input is unwired.",
        "height": "Coefficient height when the image input is unwired.",
        "interpolation": "Interpolation of the radial window from its one-dimensional prototype.",
        "kaiser_beta": "Kaiser taper strength when Window is Kaiser.",
        "tukey_alpha": "Fraction of the Tukey window covered by its cosine taper.",
        "gaussian_std": "Standard deviation of the Gaussian prototype in pixels.",
    }
    input_help = {"image": "Optional intensity image. Its grid sets the window dimensions."}

    def process(self, inputs):
        p = self.parameters
        source = inputs.get("image")
        if source is None:
            shape = int(p["height"]), int(p["width"])
            if shape[0] * shape[1] > _MAX_PIXELS:
                raise ValidationError("The window grid can have up to 2.1 million pixels")
        else:
            samples = _image_samples(source)
            color = _color_samples(source, samples)
            shape = samples.shape[:2]
        kind = p["window"]
        parameters = {"kaiser": "kaiser_beta", "tukey": "tukey_alpha", "gaussian": "gaussian_std"}
        specification = (kind, float(p[parameters[kind]])) if kind in parameters else kind
        filters = _filters()
        if p["axes"] == "radial":
            weights = filters.window(
                specification, shape, warp_kwargs={"order": _INTERPOLATION[p["interpolation"]]}
            )
        else:
            from scipy.signal import get_window

            height, width = shape
            rows = (
                np.ones(height)
                if p["axes"] == "x"
                else get_window(specification, height, fftbins=False)
            )
            columns = (
                np.ones(width)
                if p["axes"] == "y"
                else get_window(specification, width, fftbins=False)
            )
            weights = np.outer(rows, columns)
        image = NO_VALUE
        if source is not None:
            values = color * (weights if color.ndim == 2 else weights[..., None])
            if samples.ndim == 3 and samples.shape[2] == 4:
                values = np.dstack((values, samples[..., 3]))
            image = ImageArray(values, image_format(source))
        return Result(
            {
                "window": ImageArray(weights, "gray"),
                "image": image,
                "coherent_gain": float(weights.mean()),
            }
        )
