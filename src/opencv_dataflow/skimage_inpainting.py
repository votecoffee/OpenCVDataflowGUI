"""Bounded biharmonic interpolation of explicitly masked 2D intensity samples."""

import math

import numpy as np

from .core import Block, Port, Result
from .images import ImageArray, image_format
from .parameter_validation import ValidationError
from .processing import image_value
from .selection import selection_mask
from .skimage_restoration import _restoration_module


class InpaintBiharmonic(Block):
    type_id, title = "skimage.inpaint_biharmonic", "Biharmonic inpaint"
    category = block_type = "Image processing"
    subtype = "Restoration"
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("image"), Port("filled_mask"))
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {
        "split_into_regions": False,
        "channel_axis": "auto",
        "mask_alignment": "same_frame",
        "output_depth": "preserve",
    }
    parameter_choices = {
        "channel_axis": ("auto", "none", "last"),
        "mask_alignment": ("same_frame", "pixel_grid"),
        "output_depth": ("preserve", "float64"),
    }
    parameter_help = {
        "split_into_regions": "Solve independent groups separately to reduce memory. "
        "Holes that share a stencil neighborhood are grouped together.",
        "channel_axis": "Auto detects the layout. None expects 2D grayscale. Last expects "
        "RGB/BGR(A) with channels on the final axis.",
        "mask_alignment": "Same frame checks provenance. Pixel grid permits a separately "
        "loaded mask with matching dimensions and pixel positions.",
        "output_depth": "Preserve the input dtype or return float64 in original intensity units.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A) intensity samples. Unknown intensity samples may be "
        "nonfinite. Alpha passes through.",
        "mask": "Nonzero uint8 samples mark unknown pixels. Supply a mask or region.",
        "region": "Rectangle, circle or polygon of unknown pixels. Intersects a wired mask.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["split_into_regions"]) is not bool:
            raise ValidationError("Split into regions must be on or off", "split_into_regions")

    @staticmethod
    def _check_split_work(unknown):
        from scipy import ndimage

        # The native split path groups holes after dilation and extends each
        # group's bounding box by two pixels for the biharmonic stencil.
        dilated = ndimage.binary_dilation(unknown)
        labels, count = ndimage.label(dilated, structure=np.ones((3, 3), dtype=bool))
        if count > 512:
            raise ValidationError("Too many split inpaint regions. Use a combined solve")
        labels[~unknown] = 0
        local_pixels = sum(
            math.prod(
                min(axis.stop + 2, limit) - max(axis.start - 2, 0)
                for axis, limit in zip(box, unknown.shape, strict=True)
            )
            for box in ndimage.find_objects(labels, max_label=count)
        )
        if local_pixels > 8_400_000:
            raise ValidationError("Split inpaint regions exceed the working area limit")

    def process(self, inputs):
        source = inputs["image"]
        rows, cols = source.shape[:2]
        if min(rows, cols) < 2 or max(rows, cols) > 16384 or rows * cols > 2_100_000:
            raise ValidationError(
                "Inpainting needs at least 2×2 pixels and supports up to "
                "2.1M pixels and 16384 pixels per axis"
            )
        array = image_value(source, require_finite=False)
        color = array.ndim == 3
        encoding = image_format(source)
        if color and encoding not in ("rgb", "bgr", "rgba", "bgra"):
            raise ValidationError("Convert HSV/Lab to grayscale or RGB/BGR before inpainting")
        p = self.parameters
        if p["channel_axis"] not in ("auto", "last" if color else "none"):
            raise ValidationError("Channel axis disagrees with image layout", "channel_axis")
        mask = selection_mask(inputs, source, match_mask_frame=p["mask_alignment"] == "same_frame")
        if mask is None:
            raise ValidationError("Connect a mask or region to identify unknown pixels")
        unknown = mask != 0
        count = int(np.count_nonzero(unknown))
        if count == unknown.size:
            raise ValidationError("Biharmonic inpainting needs known pixels")
        if count > 25_000:
            raise ValidationError("Biharmonic inpainting supports up to 25000 unknown pixels")

        samples = array[..., :3] if color else array
        known = samples[~unknown]
        if not np.isfinite(known).all():
            raise ValidationError("Known intensity samples must be finite")
        if known.min() < -1e12 or known.max() > 1e12:
            raise ValidationError("Known intensity samples must be within +/-1e12")
        if color and array.shape[2] == 4 and not np.isfinite(array[..., 3]).all():
            raise ValidationError("Alpha samples must be finite to pass through")

        depth = array.dtype if p["output_depth"] == "preserve" else np.dtype(np.float64)
        output = array.astype(depth, copy=True)
        if count:
            if p["split_into_regions"]:
                self._check_split_work(unknown)
            work = samples.astype(np.float64)
            work[unknown] = 0
            restored = _restoration_module().inpaint_biharmonic(
                work,
                unknown,
                split_into_regions=p["split_into_regions"],
                channel_axis=-1 if color else None,
            )[unknown]
            if not np.isfinite(restored).all():
                raise ValidationError("Biharmonic inpainting did not produce finite estimates")
            if depth.kind in "iu":
                limits = np.iinfo(depth)
                restored = np.rint(restored).clip(limits.min, limits.max)
            target = output[..., :3] if color else output
            target[unknown] = restored
        return Result(
            {"image": ImageArray(output, encoding), "filled_mask": mask},
            message=f"Filled {count} unknown pixels",
        )
