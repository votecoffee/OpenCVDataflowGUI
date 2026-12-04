"""Native Roberts cross responses on images and explicit volume slices."""

import numpy as np

from .active_contours import _color_samples, _luminance
from .core import Block, Port, Result
from .images import ImageArray
from .parameter_validation import ValidationError
from .payloads import NO_VALUE
from .processing import image_value
from .selection import selection_mask
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .skimage_histogram_match import _check_size, _volume_array, _volume_selection
from .skimage_regions import INSTALL

# SimpleITK sample arrays are Z, Y, X. Moving the normal leaves each plane in native order.
_PLANES = {"xy": (0, "z"), "xz": (1, "y"), "yz": (2, "x")}


def _filter_plane(operation, values, selected, mask_mode):
    with np.errstate(over="ignore", invalid="ignore"):
        result = operation(values, mask=selected if mask_mode == "valid_neighborhood" else None)
    if selected is not None and mask_mode == "output":
        result[~selected] = 0
    if not np.isfinite(result).all():
        raise ValidationError("Roberts response exceeds the working precision")
    return result


class _Roberts(Block):
    category = block_type = "Image processing"
    subtype = "Edges"
    defaults = {
        "response": "magnitude",
        "preserve_range": True,
        "output_depth": "auto",
        "mask_mode": "output",
    }
    parameter_choices = {
        "response": ("magnitude", "positive_diagonal", "negative_diagonal"),
        "output_depth": ("auto", "float32", "float64"),
        "mask_mode": ("output", "valid_neighborhood"),
    }
    parameter_help = {
        "response": "Roberts cross magnitude or one of the native signed diagonal responses.",
        "preserve_range": "Keep raw samples. Off uses scikit-image normalization for integers.",
        "output_depth": "Floating response precision. Auto follows the native float type.",
        "mask_mode": "Zero outside the mask or apply scikit-image's eroded mask on each plane.",
    }
    output_help = {
        "response": "Roberts response on the source grid.",
        "info": "Response convention, precision and selection details.",
    }
    flow_primary = ("response",)
    payload_reference = "image"
    parallel_safe = preview_safe = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["preserve_range"]) is not bool:
            raise ValidationError("Preserve range must be on or off", "preserve_range")

    def _prepare(self, values):
        try:
            from skimage import filters
            from skimage.util import img_as_float
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        p = self.parameters
        depth = p["output_depth"]
        dtype = (
            np.dtype(np.float32 if values.dtype == np.float32 else np.float64)
            if depth == "auto"
            else np.dtype(depth)
        )
        working = values if p["preserve_range"] else img_as_float(values)
        with np.errstate(over="ignore", invalid="ignore"):
            working = working.astype(dtype, copy=False)
        if not np.isfinite(working).all():
            raise ValidationError("Input intensities exceed the working precision")
        operation = {
            "magnitude": filters.roberts,
            "positive_diagonal": filters.roberts_pos_diag,
            "negative_diagonal": filters.roberts_neg_diag,
        }[p["response"]]
        return working, operation

    def _info(self, samples, selected):
        p = self.parameters
        return {
            "response": p["response"],
            "preserve_range": p["preserve_range"],
            "output_depth": samples.dtype.name,
            "mask_mode": p["mask_mode"],
            "selected_samples": samples.size
            if selected is None
            else int(np.count_nonzero(selected)),
        }


class RobertsEdges(_Roberts):
    type_id, title = "skimage.roberts", "Roberts cross edges"
    description = "Measure Roberts magnitude or signed diagonal edges in a 2D image."
    process_inputs_readonly = True
    inputs = (
        Port("image"),
        Port("mask", required=False, visual_type="mask", required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("response"), Port("info", "data"))
    input_help = {
        "image": "Grayscale or RGB/BGR(A) image. Color is converted to luminance.",
        "mask": "Optional uint8 selection on the image grid.",
        "region": "Optional image-space area intersected with the mask.",
    }

    def process(self, inputs):
        source = inputs["image"]
        _check_size(source.shape[:2])
        values = _color_samples(source, image_value(source))
        working, operation = self._prepare(values)
        gray = _luminance(source, working).astype(working.dtype, copy=False)
        mask = selection_mask(inputs, source)
        selected = None if mask is None else mask != 0
        output = _filter_plane(operation, gray, selected, self.parameters["mask_mode"])
        return Result(
            {"response": ImageArray(output, "gray"), "info": self._info(output, selected)},
            message="Roberts cross response",
        )


class RobertsVolume(_Roberts):
    type_id, title = "skimage.roberts_volume", "Roberts cross on volume slices"
    description = "Apply 2D Roberts filtering independently on every plane of a calibrated volume."
    process_inputs_readonly = True
    defaults = {**_Roberts.defaults, "plane": "xy"}
    parameter_choices = {**_Roberts.parameter_choices, "plane": tuple(_PLANES)}
    parameter_help = {
        **_Roberts.parameter_help,
        "plane": "Filter each XY, XZ or YZ plane along the corresponding source-grid normal.",
    }
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("response", "sitk"), Port("info", "data"))
    input_help = {
        "image": "Scalar 3D SimpleITK volume. Plane names use its local XYZ index axes.",
        "mask": "Optional nonzero selection on the same physical grid.",
    }

    def process(self, inputs):
        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        selected = _volume_selection(inputs.get("mask"), source, sitk)
        working, operation = self._prepare(values)
        plane = self.parameters["plane"]
        axis, normal = _PLANES[plane]
        planes = np.moveaxis(working, axis, 0)
        out = np.empty_like(working)
        output_planes = np.moveaxis(out, axis, 0)
        selection_planes = np.moveaxis(selected, axis, 0) if selected is not None else None
        mask_mode = self.parameters["mask_mode"]
        completed = 0
        for index, samples in enumerate(planes):
            if self._cancelled():
                break
            selection = None if selection_planes is None else selection_planes[index]
            output_planes[index] = _filter_plane(operation, samples, selection, mask_mode)
            completed += 1
        if completed < len(planes) or self._cancelled():
            return Result(
                {"response": NO_VALUE, "info": {"status": "cancelled", "slices": completed}},
                passed=False,
                fail_reasons=["roberts_cancelled"],
                message="Roberts slice filtering cancelled",
            )
        native = sitk.GetImageFromArray(out, isVector=False)
        set_information(native, image_metadata(source))
        info = {
            **self._info(out, selected),
            "plane": plane,
            "normal_axis": normal,
            "slices": completed,
        }
        return Result(
            {"response": MedicalImage(native, self.input_payloads["image"]), "info": info},
            message=f"Roberts {plane.upper()} across {completed:,} slices",
        )
