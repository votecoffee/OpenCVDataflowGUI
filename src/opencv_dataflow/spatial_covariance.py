"""Covariance of real or complex image patches sampled on a source pixel grid."""

import math

import cv2
import numpy as np

from .core import Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, require_same_frame
from .processing import ImageTool, gray_image, image_value
from .selection import selection_mask
from .tickets import ticket_key

DEPTHS = (np.uint8, np.uint16, np.float32, np.float64)
MAX_PIXELS = 2_100_000
MAX_FEATURES = 256
MAX_PRODUCTS = 160_000_000
BATCH_VALUES = 131_072
STATISTICS = ("population_covariance", "sample_covariance", "second_moment")


def eligible_positions(selection, window, stride):
    """Indices into the strided window grid whose entire footprint is selected."""
    height, width = selection.shape
    rows, cols = window
    sy, sx = stride
    integral = cv2.integral((selection != 0).astype(np.uint8), sdepth=cv2.CV_32S)
    bottom = slice(rows, height + 1, sy)
    top = slice(0, height - rows + 1, sy)
    right = slice(cols, width + 1, sx)
    left = slice(0, width - cols + 1, sx)
    counts = integral[bottom, right] - integral[top, right]
    counts -= integral[bottom, left] - integral[top, left]
    return np.flatnonzero(counts == rows * cols)


def patch_batches(signal, selection, window, stride):
    sy, sx = stride
    features = math.prod(window)
    view = np.lib.stride_tricks.sliding_window_view(signal, window)[::sy, ::sx]
    candidates = view.shape[0] * view.shape[1]
    positions = None if selection is None else eligible_positions(selection, window, stride)
    count = candidates if positions is None else len(positions)
    batch_size = BATCH_VALUES // features

    def batches():
        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            loc = np.arange(start, end) if positions is None else positions[start:end]
            y, x = np.divmod(loc, view.shape[1])
            # Each row is one patch vector, flattened down columns within a patch.
            yield view[y, x].transpose(0, 2, 1).reshape(-1, features)

    return candidates, count, batches


def estimate_covariance(batches, count, statistic):
    anchor = next(batches())[0].copy()
    offset = np.zeros_like(anchor)
    covariance = np.zeros((len(anchor), len(anchor)), dtype=anchor.dtype)
    divisor = count - (statistic == "sample_covariance")
    # Anchored means preserve variation on a large common DC level.
    with np.errstate(over="ignore", invalid="ignore"):
        for vectors in batches():
            offset += ((vectors - anchor) / count).sum(axis=0)
        for vectors in batches():
            if statistic != "second_moment":
                vectors = (vectors - anchor) - offset
            vectors = vectors / math.sqrt(divisor)
            covariance += vectors.T @ vectors.conj()
        covariance = covariance * 0.5 + covariance.T.conj() * 0.5
        mean = anchor + offset
    if not np.isfinite(covariance).all() or not np.isfinite(mean).all():
        raise ValidationError(
            "Patch covariance exceeds finite double precision. Rescale the image."
        )
    return covariance, mean


class SpatialTextureCovariance(ImageTool):
    type_id, title, subtype = (
        "cv.spatial_texture_covariance",
        "Spatial texture covariance",
        "Statistics",
    )
    description = "Measure spatial texture by comparing intensity variation within sliding patches."
    inputs = (
        Port("image"),
        Port("imaginary", required=False, required_when_connected=True),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("covariance"),
        Port("imaginary_covariance", required=False),
        Port("report", "data"),
    )
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {
        "window_rows": 5,
        "window_cols": 5,
        "stride_x": 1,
        "stride_y": 1,
        "statistic": "population_covariance",
    }
    parameter_choices = {"statistic": STATISTICS}
    parameter_ranges = {
        "window_rows": NumericRange(1, MAX_FEATURES, whole=True),
        "window_cols": NumericRange(1, MAX_FEATURES, whole=True),
        "stride_x": NumericRange(1, MAX_PIXELS, whole=True),
        "stride_y": NumericRange(1, MAX_PIXELS, whole=True),
    }
    parameter_help = {
        "window_rows": "Patch height in source pixels.",
        "window_cols": "Patch width in source pixels.",
        "stride_x": "Horizontal step between candidate window origins.",
        "stride_y": "Vertical step between candidate window origins.",
        "statistic": "Centered covariance divided by N or N−1, "
        "or uncentered second moment divided by N.",
    }
    input_help = {
        "image": "Real image intensity. Color inputs are converted to grayscale.",
        "imaginary": "Optional monochrome imaginary samples on the same source grid.",
        "mask": "Only complete patches inside this mask contribute.",
        "region": "Intersect this region with the optional patch selection mask.",
    }
    output_help = {
        "covariance": "Float64 real matrix. Axes index patch pixels down columns.",
        "imaginary_covariance": "Float64 imaginary matrix when an imaginary image is supplied.",
        "report": "Window, stride, submitted sample count, and positional sample means.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.preview_output = "covariance"

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if int(p["window_rows"]) * int(p["window_cols"]) > MAX_FEATURES:
            raise ValidationError(
                f"Patch covariance permits at most {MAX_FEATURES} pixels per window",
                "window_rows",
                "window_cols",
            )

    def process(self, inputs):
        source = inputs["image"]
        height, width = source.shape[:2]
        if height * width > MAX_PIXELS:
            raise ValidationError("Patch covariance allows up to 2.1 million source pixels")
        p = self.parameters
        rows, cols = (int(p[key]) for key in ("window_rows", "window_cols"))
        if rows > height or cols > width:
            raise ValidationError("Patch window must fit the image", "window_rows", "window_cols")
        sx, sy = (int(p[key]) for key in ("stride_x", "stride_y"))
        selection = selection_mask(inputs, source)
        signal = self.signal_image(inputs)
        features = rows * cols
        candidates, count, batches = patch_batches(signal, selection, (rows, cols), (sy, sx))
        statistic = p["statistic"]
        if count < 1:
            raise ValidationError("No complete patch fits the selected pixels")
        if count < 2 and statistic == "sample_covariance":
            raise ValidationError("Sample covariance requires at least two patches", "statistic")
        if count * features**2 * (4 if signal.dtype.kind == "c" else 1) > MAX_PRODUCTS:
            raise ValidationError(
                "Patch covariance exceeds the work limit. Reduce the window or increase stride.",
                "window_rows",
                "window_cols",
                "stride_x",
                "stride_y",
            )
        covariance, mean = estimate_covariance(batches, count, statistic)
        return self.result_for(covariance, mean, (cols, rows), (sx, sy), candidates, count)

    def signal_image(self, inputs):
        source = inputs["image"]
        real = gray_image(source, DEPTHS, auto_depth=True).astype(np.float64)
        if "imaginary" not in inputs:
            return real
        other = inputs["imaginary"]
        imag = image_value(other, DEPTHS)
        if imag.shape != real.shape:
            raise ValidationError("Imaginary samples must be monochrome and match the real image")
        require_same_frame((source, other), message="Real and imaginary sample grids differ")
        first, second = (self.input_payloads[name].get("ticket") for name in ("image", "imaginary"))
        if first is not None and second is not None and ticket_key(first) != ticket_key(second):
            raise ValidationError("Real and imaginary samples belong to different tickets")
        signal = real.astype(np.complex128)
        signal.imag = imag
        return signal

    def result_for(self, covariance, mean, window, stride, candidates, count):
        complex_input = covariance.dtype.kind == "c"
        axes = {
            "model": "spatial_patch_covariance_v1",
            "window_size": list(window),
            "feature_order": "column_major",
            "statistic": self.parameters["statistic"],
        }
        metadata = {"covariance_axes": axes}
        report = {
            **axes,
            "stride": list(stride),
            "candidate_count": candidates,
            "sample_count": count,
            "mean_real": mean.real.tolist(),
            "mean_imaginary": mean.imag.tolist() if complex_input else None,
        }
        graphics = {}
        if self.generate_graphics:
            peak = float(np.max(np.abs(covariance.real)))
            if complex_input:
                peak = max(peak, float(np.max(np.abs(covariance.imag))))
            values = covariance.real
            if peak:
                # Scale components separately so a display magnitude cannot overflow.
                values = np.hypot(covariance.real / peak, covariance.imag / peak)
            preview = cv2.normalize(values, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            graphics["covariance magnitude"] = cv2.applyColorMap(preview, cv2.COLORMAP_TURBO)
        return Result(
            {
                "covariance": np.ascontiguousarray(covariance.real),
                "imaginary_covariance": np.ascontiguousarray(covariance.imag)
                if complex_input
                else NO_VALUE,
                "report": report,
            },
            payloads={key: metadata for key in ("covariance", "imaginary_covariance")},
            graphics=graphics,
            message=f"{count:,} patches · {len(mean)} × {len(mean)} covariance",
        )
