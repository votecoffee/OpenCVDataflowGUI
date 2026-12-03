"""Bounded scikit-image restoration for 2D inspection images."""

import math
from abc import abstractmethod

import numpy as np

from .core import Block, Port, Result
from .images import DepthArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .processing import encoded_result, image_value
from .selection import RegionalOperation, selection_mask
from .skimage_regions import INSTALL


def _restoration_module():
    try:
        from skimage import restoration
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return restoration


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

        restoration = _restoration_module()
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


class _TotalVariation(RegionalOperation, Block):
    category = block_type = "Image processing"
    subtype = "Restoration"
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("image"),)
    preview_safe = parallel_safe = True
    defaults = {"iterations": 60, "channel_axis": "auto", "output_depth": "preserve"}
    parameter_choices = {
        "channel_axis": ("auto", "none", "last"),
        "output_depth": ("preserve", "float64"),
    }
    parameter_ranges = {
        "weight": NumericRange(1e-6, 1e4),
        "tolerance": NumericRange(1e-12, 1),
        "iterations": NumericRange(1, 200, whole=True),
    }
    parameter_help = {
        "iterations": "Maximum solver iterations. The image sample count multiplied by iterations "
        "must fit within 400 million.",
        "channel_axis": "Auto detects the layout. None expects 2D grayscale. Last expects color "
        "channels on the final axis and processes them independently.",
        "output_depth": "Preserve the input dtype or return float64 in original intensity units.",
    }
    input_help = {
        "image": "Finite grayscale or RGB/BGR(A) in uint8, uint16, int16, float32 or float64. "
        "Alpha is copied. Integer samples are scaled by their dtype maximum inside the solver.",
        "mask": "Select pixels to replace. The solver uses the full image and keeps the original "
        "pixels outside the selection.",
        "region": "Select a rectangle, circle or polygon. Intersects a wired mask.",
    }

    def process(self, inputs):
        source = inputs["image"]
        rows, cols = source.shape[:2]
        if min(rows, cols) < 2 or max(rows, cols) > 16384 or rows * cols > 2_100_000:
            raise ValidationError(
                "TV denoise needs at least 2×2 pixels and supports up to "
                "2.1M pixels and 16384 pixels per axis"
            )
        array = image_value(source)
        color = array.ndim == 3
        encoding = image_format(source)
        if color and encoding not in ("rgb", "bgr", "rgba", "bgra"):
            raise ValidationError("Convert HSV/Lab to grayscale or RGB/BGR before TV denoising")
        p = self.parameters
        if p["channel_axis"] not in ("auto", "last" if color else "none"):
            raise ValidationError("Channel axis disagrees with image layout", "channel_axis")
        samples = array[..., :3] if color else array
        if samples.size * p["iterations"] > 400_000_000:
            raise ValidationError("TV denoising work exceeds the limit. Reduce image or iterations")
        limits = np.iinfo(array.dtype) if array.dtype.kind in "iu" else None
        if limits is None and np.any(np.abs(samples) > 1e6):
            raise ValidationError("Float TV denoising intensities must be within +/-1e6")
        image = samples.astype(np.float64)
        if limits is not None:
            image /= limits.max
        options = {
            "weight": float(p["weight"]),
            "eps": float(p["tolerance"]),
            "max_num_iter": int(p["iterations"]),
            "channel_axis": -1 if color else None,
        }
        output = self._denoise(_restoration_module(), image, options)
        if limits is not None:
            output *= limits.max
        if not np.isfinite(output).all():
            raise ValidationError("TV denoising did not produce finite results")
        if p["output_depth"] == "preserve":
            if limits is not None:
                output = np.clip(np.rint(output), limits.min, limits.max)
            output = output.astype(array.dtype, copy=False)
        if color and array.shape[2] == 4:
            output = np.concatenate((output, array[..., 3:]), axis=2)
        return encoded_result(output, source, message=f"Denoised {cols}×{rows} pixels")

    @abstractmethod
    def _denoise(self, restoration, image, options):
        raise NotImplementedError


class TVChambolle(_TotalVariation):
    type_id, title = "skimage.denoise_tv_chambolle", "TV denoise (Chambolle)"
    process_inputs_readonly = True
    defaults = {**_TotalVariation.defaults, "weight": 0.1, "tolerance": 2e-4}
    parameter_help = {
        **_TotalVariation.parameter_help,
        "weight": "Larger values smooth more. Uses scaled integer or original float samples.",
        "tolerance": "Stop when the energy change is smaller than this fraction of initial energy.",
    }

    def _denoise(self, restoration, image, options):
        return restoration.denoise_tv_chambolle(image, **options)


class TVBregman(_TotalVariation):
    type_id, title = "skimage.denoise_tv_bregman", "TV denoise (Bregman)"
    process_inputs_readonly = True
    defaults = {
        **_TotalVariation.defaults,
        "weight": 5.0,
        "tolerance": 1e-3,
        "variation": "isotropic",
    }
    parameter_choices = {
        **_TotalVariation.parameter_choices,
        "variation": ("isotropic", "anisotropic"),
    }
    parameter_help = {
        **_TotalVariation.parameter_help,
        "weight": "Smaller values smooth more. Uses scaled integer or original float samples.",
        "tolerance": "Stop when the solver's L2 change measure falls below this tolerance.",
        "variation": "Isotropic combines gradients by magnitude. Anisotropic penalizes each "
        "spatial direction separately.",
    }

    def _denoise(self, restoration, image, options):
        solve = restoration.denoise_tv_bregman
        settings = {**options, "isotropic": self.parameters["variation"] == "isotropic"}
        if settings["channel_axis"] is None:
            return solve(image, **settings)
        # scikit-image 0.26 reuses work buffers across channels, making this
        # native color path sensitive to channel order. Solve fresh per plane.
        settings["channel_axis"] = None
        output = np.empty_like(image)
        for channel in range(image.shape[-1]):
            output[..., channel] = solve(image[..., channel], **settings)
        return output
