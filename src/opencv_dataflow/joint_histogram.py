"""Two-dimensional histograms over image channels with optional training masks."""

import cv2
import numpy as np

from .core import Block, Port, Result
from .histogram import CHANNEL_CHOICES, HISTOGRAM_CHANNELS
from .images import image_format
from .parameter_validation import NumericRange, ValidationError
from .processing import image_value
from .selection import SELECTION_INPUTS, selection_mask

JOINT_HISTOGRAM = "joint_histogram_v1"
MAX_BINS = 256


def is_joint_histogram(record):
    return isinstance(record, dict) and record.get("model") == JOINT_HISTOGRAM


def read_joint_histogram(record):
    if not is_joint_histogram(record):
        raise ValidationError("Connect a joint histogram")
    channels = record.get("channels")
    if (
        not isinstance(channels, list)
        or len(channels) != 2
        or any(label not in CHANNEL_CHOICES for label in channels)
        or channels[0] == channels[1]
    ):
        raise ValidationError("Joint histogram needs two distinct channel names")
    ranges = record.get("ranges")
    if (
        not isinstance(ranges, list)
        or len(ranges) != 2
        or any(
            not isinstance(pair, list) or len(pair) != 2
            or any(type(value) is not int for value in pair)
            or not 0 <= pair[0] < pair[1] <= 256
            for pair in ranges
        )
    ):
        raise ValidationError("Joint histogram ranges require increasing 8-bit bin bounds")
    raw = record.get("counts")
    if (
        not isinstance(raw, list) or not 2 <= len(raw) <= MAX_BINS
        or any(not isinstance(row, list) or not 2 <= len(row) <= MAX_BINS for row in raw)
        or any(len(row) != len(raw[0]) for row in raw)
    ):
        raise ValidationError("Joint histogram counts must be a rectangular 2–256 bin grid per axis")
    try:
        counts = np.asarray(raw, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValidationError("Joint histogram counts must be numeric") from exc
    if (
        counts.shape != (len(raw), len(raw[0]))
        or not np.isfinite(counts).all() or np.any(counts < 0)
        or not 0 < counts.max() <= np.finfo(np.float32).max
    ):
        raise ValidationError("Joint histogram needs finite, nonnegative and nonempty counts")
    return channels, ranges, counts


def joint_image_channels(source, channels):
    image = image_value(source)
    if image.dtype != np.uint8:
        raise ValidationError("Joint histograms require an 8-bit image")
    labels = HISTOGRAM_CHANNELS[image_format(source)]
    if any(label not in labels for label in channels):
        raise ValidationError("Both joint histogram channels must be present in the image")
    return image, [labels.index(label) for label in channels]


class JointHistogram(Block):
    type_id, title = "inspect.joint_histogram", "Joint channel histogram"
    category, block_type, subtype = "Image processing", "Image processing", "Statistics"
    inputs = SELECTION_INPUTS
    outputs = (Port("histogram", "data"), Port("plot"))
    process_inputs_readonly = parallel_safe = preview_safe = True
    defaults = {
        "x_channel": "H", "y_channel": "S",
        "x_bins": 50, "y_bins": 60,
        "x_min": 0, "x_max": 180, "y_min": 0, "y_max": 256,
    }
    parameter_choices = {"x_channel": CHANNEL_CHOICES, "y_channel": CHANNEL_CHOICES}
    parameter_ranges = {
        "x_bins": NumericRange(2, MAX_BINS, whole=True),
        "y_bins": NumericRange(2, MAX_BINS, whole=True),
        **dict.fromkeys(("x_min", "x_max", "y_min", "y_max"), NumericRange(0, 256, whole=True)),
    }
    parameter_help = {
        "x_channel": "Channel on the horizontal plot axis. Convert the input to the intended color space first.",
        "y_channel": "Channel on the vertical plot axis. Choose a different channel from X.",
        "x_min": "Inclusive lower bound on the horizontal axis.",
        "x_max": "Exclusive upper bound on the horizontal axis.",
        "y_min": "Inclusive lower bound on the vertical axis.",
        "y_max": "Exclusive upper bound on the vertical axis.",
    }
    input_help = {
        "image": "8-bit color image with both selected channels.",
        "mask": "Optional sample mask. Nonzero pixels contribute to the histogram.",
        "region": "Optional sample region, intersected with the mask if both are connected.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["x_channel"] == p["y_channel"]:
            raise ValidationError("Choose two distinct histogram channels", "x_channel", "y_channel")
        for axis in ("x", "y"):
            lower, upper = f"{axis}_min", f"{axis}_max"
            if float(p[lower]) >= float(p[upper]):
                raise ValidationError("Lower bin bound must be below the upper bound", lower, upper)

    def process(self, inputs):
        p = self.parameters
        channels = [p["x_channel"], p["y_channel"]]
        image, indexes = joint_image_channels(inputs["image"], channels)
        dims = [int(p["x_bins"]), int(p["y_bins"])]
        ranges = [[int(p["x_min"]), int(p["x_max"])], [int(p["y_min"]), int(p["y_max"])]]
        mask = selection_mask(inputs, image)
        counts = cv2.calcHist([image], indexes, mask, dims, ranges[0] + ranges[1])
        peak = float(counts.max())
        if peak == 0:
            raise ValidationError("No selected samples lie inside both histogram ranges")
        samples = int(counts.sum(dtype=np.float64))
        display = np.rint(np.flipud(counts.T) * (255.0 / peak)).astype(np.uint8)
        display = cv2.resize(display, (320, 240), interpolation=cv2.INTER_NEAREST)
        plot = cv2.applyColorMap(display, cv2.COLORMAP_VIRIDIS)
        record = {
            "model": JOINT_HISTOGRAM, "channels": channels, "ranges": ranges,
            "counts": counts.astype(np.int64).tolist(), "samples": samples,
        }
        # Both outputs describe channel space, independent of the source pixel grid.
        return Result(
            {"histogram": record, "plot": plot},
            payloads={"histogram": {}, "plot": {}},
            message=f"{samples} samples in the {'/'.join(channels)} histogram",
        )
