"""Native Laplacian stencils with explicit boundaries and optional voxel calibration."""

import numpy as np
from scipy.ndimage import binary_erosion, convolve

from .active_contours import _color_samples, _luminance
from .core import Block, Port, Result
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .processing import image_value
from .selection import selection_mask
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .skimage_histogram_match import _check_size, _volume_array, _volume_selection
from .skimage_regions import INSTALL


def _spatial_kernel(native_laplacian, ndim, spacing, sign):
    shape = (3,) * ndim
    _, kernel = native_laplacian(ndim, shape)
    weights = np.ones(ndim)
    if spacing is not None:
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            weights = np.square(np.reciprocal(np.asarray(spacing, dtype=np.float64)))
            center = 2 * weights.sum()
        if not np.isfinite(center) or np.any(weights <= 0):
            raise ValidationError("Voxel spacing exceeds the Laplacian weight range")
        for axis, weight in enumerate(weights[::-1]):
            index = [1] * ndim
            index[axis] = 0
            kernel[tuple(index)] = -weight
            index[axis] = 2
            kernel[tuple(index)] = -weight
        kernel[(1,) * ndim] = center
    if sign == "laplacian":
        kernel *= -1
    return kernel, weights


class _Laplacian(Block):
    category = block_type = "Image processing"
    subtype = "Edges"
    defaults = {
        "mode": "reflect",
        "cval": 0.0,
        "sign": "negative_laplacian",
        "mask_mode": "output",
        "preserve_range": True,
        "output_depth": "auto",
    }
    parameter_choices = {
        "mode": ("reflect", "constant", "nearest", "mirror", "wrap"),
        "sign": ("negative_laplacian", "laplacian"),
        "mask_mode": ("output", "valid_neighborhood"),
        "output_depth": ("auto", "float32", "float64"),
    }
    parameter_ranges = {"cval": NumericRange()}
    parameter_help = {
        "mode": "Boundary handling for the fixed center-and-axis-neighbor stencil.",
        "cval": "Constant border sample in the working intensity units.",
        "sign": "Negative Laplacian is the native scikit-image sign, with a positive center.",
        "mask_mode": "Clip the output or require a full 3-sample neighborhood inside the mask.",
        "preserve_range": "Keep raw intensities. Off uses scikit-image normalization for integers.",
        "output_depth": "Floating precision for signed responses. Auto follows the native type.",
    }
    output_help = {
        "response": "Signed Laplacian response on the source grid.",
        "info": "Stencil dimensions, center coefficient, physical weights and border settings.",
    }
    payload_reference = "image"
    flow_primary = ("response",)
    parallel_safe = preview_safe = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["preserve_range"]) is not bool:
            raise ValidationError("Preserve range must be on or off", "preserve_range")

    def _compute(self, values, selected, *, source=None, spacing=None):
        try:
            from skimage.restoration.uft import laplacian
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
            if source is not None:
                working = _luminance(source, working).astype(dtype, copy=False)
        if not np.isfinite(working).all():
            raise ValidationError("Input intensities exceed the working precision")

        kernel, weights = _spatial_kernel(laplacian, working.ndim, spacing, p["sign"])
        if selected is not None and p["mask_mode"] == "valid_neighborhood":
            selected = binary_erosion(selected, structure=np.ones(kernel.shape, dtype=bool))
        response = convolve(working, kernel, mode=p["mode"], cval=float(p["cval"]))
        if selected is not None:
            response[~selected] = 0
        if not np.isfinite(response).all():
            raise ValidationError("Laplacian response exceeds the working precision")
        return response, {
            "sign": p["sign"],
            "mode": p["mode"],
            "cval": float(p["cval"]) if p["mode"] == "constant" else None,
            "mask_mode": p["mask_mode"],
            "stencil_shape": list(kernel.shape),
            "nonzero_coefficients": int(np.count_nonzero(kernel)),
            "axis_weights_xyz": weights.tolist(),
            "center_coefficient": float(kernel[(1,) * working.ndim]),
            "derivative_units": "physical" if spacing is not None else "samples",
            "output_depth": dtype.name,
            "selected_samples": response.size
            if selected is None
            else int(np.count_nonzero(selected)),
        }


class LaplaceEdges(_Laplacian):
    type_id, title = "skimage.laplace", "Laplacian edges (scikit-image)"
    description = "Apply a signed scikit-image Laplacian stencil to a grayscale or color image."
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
        "region": "Image-space area intersected with any mask.",
    }

    def process(self, inputs):
        source = inputs["image"]
        _check_size(source.shape[:2])
        values = _color_samples(source, image_value(source))
        mask = selection_mask(inputs, source)
        selected = None if mask is None else mask != 0
        response, info = self._compute(values, selected, source=source)
        return Result(
            {"response": ImageArray(response, "gray"), "info": info},
            message="Laplacian edge response",
        )


class LaplaceVolume(_Laplacian):
    type_id, title = "skimage.laplace_volume", "Volume Laplacian"
    description = "Apply a signed Laplacian stencil to a calibrated scalar volume."
    process_inputs_readonly = True
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("response", "sitk"), Port("info", "data"))
    defaults = {**_Laplacian.defaults, "derivative_units": "samples"}
    parameter_choices = {
        **_Laplacian.parameter_choices,
        "derivative_units": ("samples", "physical"),
    }
    parameter_help = {
        **_Laplacian.parameter_help,
        "derivative_units": "Physical mode weights each axis by inverse squared voxel spacing.",
    }
    input_help = {
        "image": "Scalar 3D SimpleITK volume.",
        "mask": "Optional nonzero selection on the same physical grid.",
    }

    def process(self, inputs):
        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        selected = _volume_selection(inputs.get("mask"), source, sitk)
        spacing = source.GetSpacing() if self.parameters["derivative_units"] == "physical" else None
        response, info = self._compute(values, selected, spacing=spacing)
        native = sitk.GetImageFromArray(response, isVector=False)
        set_information(native, image_metadata(source))
        info["spacing_xyz"] = list(source.GetSpacing())
        return Result(
            {"response": MedicalImage(native, self.input_payloads["image"]), "info": info},
            message=f"Volume Laplacian · {info['derivative_units']} units",
        )
