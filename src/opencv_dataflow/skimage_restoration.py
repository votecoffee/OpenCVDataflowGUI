"""Bounded scikit-image restoration for 2D inspection images."""

import math

import numpy as np

from .core import Block, Port, Result
from .images import DepthArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .selection import selection_mask
from .skimage_regions import INSTALL


class RollingBall(Block):
    type_id, title = "skimage.rolling_ball", "Rolling-ball background subtraction"
    category = block_type = "Image processing"
    subtype = "Restoration"
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("background"),
        Port("valid_mask"),
        Port("preview"),
        Port("statistics", "data"),
    )
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "kernel": "ball",
        "radius": 6.0,
        "kernel_height": 25,
        "kernel_width": 25,
        "kernel_intensity": 16.0,
        "foreground_polarity": "bright",
        "missing_pixels": "reject",
        "workers": 1,
    }
    parameter_choices = {
        "kernel": ("ball", "ellipsoid"),
        "foreground_polarity": ("bright", "dark"),
        "missing_pixels": ("reject", "propagate_nan"),
    }
    parameter_ranges = {
        "radius": NumericRange(1, 128),
        "kernel_height": NumericRange(3, 257, whole=True, odd=True),
        "kernel_width": NumericRange(3, 257, whole=True, odd=True),
        "kernel_intensity": NumericRange(1e-12, 1e12),
        "workers": NumericRange(1, 8, whole=True),
    }
    parameter_help = {
        "kernel": "A ball couples spatial radius to intensity height. An ellipsoid controls "
        "spatial size and peak intensity separately.",
        "radius": "Ball radius in pixels. Use a radius larger than the feature to retain. "
        "Image pixels multiplied by kernel sites must fit within 400 million.",
        "kernel_height": "Odd ellipsoid height in rows, used in ellipsoid mode.",
        "kernel_width": "Odd ellipsoid width in columns, used in ellipsoid mode.",
        "kernel_intensity": "Ellipsoid height in source intensity units. Tune separately "
        "for normalized float images and raw integer images.",
        "foreground_polarity": "Bright estimates a lower background. Dark estimates an upper "
        "background. Residual is always source minus background.",
        "missing_pixels": "Reject NaNs by default. Propagate NaN marks uncertain native "
        "neighborhoods invalid in the mask. Both modes reject infinities.",
        "workers": "Upper limit on native threads for one invocation.",
    }
    input_help = {
        "image": "2D grayscale or RGB/BGR(A) in uint8, uint16, int16, float32 or float64. "
        "Color uses luminance in original intensity units.",
        "mask": "Select output pixels. Full source neighborhoods estimate the background.",
        "region": "Select output pixels by rectangle, circle or polygon, intersected with mask.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.preview_output = "preview"
        self.exposed_outputs.remove("preview")
        self.exposed_outputs.remove("statistics")

    def process(self, inputs):
        source = inputs["image"]
        p = self.parameters
        if (
            isinstance(source, DepthArray)
            or source.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64)
            or source.ndim not in (2, 3)
            or (source.ndim == 3 and source.shape[2] not in (3, 4))
        ):
            raise ValidationError("Use a grayscale or RGB/BGR(A) intensity image")
        rows, cols = source.shape[:2]
        if not 0 < rows * cols <= 2_100_000 or max(rows, cols) > 16384:
            raise ValidationError(
                "Rolling ball supports up to 2.1M pixels and 16384 pixels per axis"
            )
        radius = float(p["radius"])
        size = 2 * math.ceil(radius) + 1
        ellipsoid = p["kernel"] == "ellipsoid"
        kernel_shape = (
            (int(p["kernel_height"]), int(p["kernel_width"])) if ellipsoid else (size, size)
        )
        if rows * cols * math.prod(kernel_shape) > 400_000_000:
            raise ValidationError("Rolling-ball work budget exceeded. Reduce kernel or image size")
        selected = selection_mask(inputs, source)
        valid = np.ones((rows, cols), dtype=bool) if selected is None else selected != 0
        selected_pixels = int(np.count_nonzero(valid))
        if not selected_pixels:
            raise ValidationError("Rolling-ball selection is empty")

        values = np.asarray(source if source.ndim == 2 else source[..., :3], dtype=np.float64)
        if np.any(np.abs(values) > 1e12):
            raise ValidationError("Rolling-ball intensities must be within +/-1e12")
        if source.ndim == 3:
            encoding = image_format(source)
            if encoding not in ("rgb", "bgr", "rgba", "bgra"):
                raise ValidationError("Convert HSV/Lab to grayscale or extract a channel first")
            weights = (0.299, 0.587, 0.114) if encoding.startswith("rgb") else (0.114, 0.587, 0.299)
            values = np.einsum("ijk,k->ij", values, weights)
        finite = np.isfinite(values)
        nansafe = not finite.all()
        if nansafe and p["missing_pixels"] == "reject":
            raise ValidationError(
                "Image contains NaNs. Choose Propagate NaN to mark invalid results"
            )
        valid &= finite
        if not valid.any():
            raise ValidationError("Rolling-ball selection has no finite image samples")

        try:
            from skimage import restoration
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        kernel = (
            restoration.ellipsoid_kernel(kernel_shape, float(p["kernel_intensity"]))
            if ellipsoid
            else None
        )
        dark = p["foreground_polarity"] == "dark"
        background = restoration.rolling_ball(
            -values if dark else values,
            radius=radius,
            kernel=kernel,
            nansafe=nansafe,
            workers=int(p["workers"]),
        )
        if dark:
            background *= -1
        valid &= np.isfinite(background)
        valid_pixels = int(np.count_nonzero(valid))
        if not valid_pixels:
            raise ValidationError("Rolling-ball selection has no valid background estimates")
        residual = np.zeros_like(values)
        np.subtract(values, background, out=residual, where=valid)
        background[~valid] = 0
        low = float(np.min(residual, where=valid, initial=np.inf))
        high = float(np.max(residual, where=valid, initial=-np.inf))
        magnitude = max(abs(low), abs(high))
        preview = (
            np.rint(np.abs(residual) / magnitude * 255).astype(np.uint8)
            if magnitude
            else np.zeros_like(residual, dtype=np.uint8)
        )
        return Result(
            {
                "image": residual,
                "background": background,
                "valid_mask": valid.astype(np.uint8) * 255,
                "preview": preview,
                "statistics": {
                    "kernel_shape_yx": list(kernel_shape),
                    "foreground_polarity": p["foreground_polarity"],
                    "selected_pixels": selected_pixels,
                    "valid_pixels": valid_pixels,
                    "residual_range": [low, high],
                },
            },
            message=f"Rolling-ball background · {valid_pixels} valid pixels",
        )
