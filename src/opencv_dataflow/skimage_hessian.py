"""Signed Hessian determinants on image and calibrated volume grids."""

import numpy as np

from .active_contours import _color_samples, _image_samples, _luminance
from .core import Block, Port, Result
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .selection import SELECTION_INPUTS, selection_mask
from .simpleitk_image import MedicalImage, require_medical, same_geometry, sitk_module
from .skimage_corners import _feature_module
from .skimage_regions import INSTALL

_SAMPLE_SIGMA = NumericRange(0.1, 64)
_PHYSICAL_SIGMA = NumericRange(1e-9, 1e9)


def _sigma(p, dimensions, limits):
    axes = p["sigma_axes"]
    if isinstance(axes, list) and not axes:
        return (float(p["sigma"]),) * dimensions
    if not isinstance(axes, list) or len(axes) != dimensions:
        raise ValidationError(f"Enter {dimensions} sigma values in image axis order", "sigma_axes")
    return tuple(limits.check(value, "Axis sigma", "sigma_axes") for value in axes)


def _float_samples(values):
    try:
        from skimage.util import img_as_float64
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return img_as_float64(values)


def _signed_preview(response):
    scale = float(np.max(np.abs(response)))
    signed = response / scale if scale else response
    # Blue represents negative values, warm red positive, and gray zero.
    return np.rint(
        np.stack((128 - 110 * signed, 128 - 48 * np.abs(signed), 128 + 110 * signed), axis=-1)
    ).astype(np.uint8)


class HessianDeterminant(Block):
    type_id, title = "skimage.hessian_matrix_det", "Hessian determinant"
    category = block_type = "Inspection"
    subtype = "Features"
    inputs = SELECTION_INPUTS
    outputs = (Port("response"),)
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = preview_safe = True
    defaults = {"method": "exact", "sigma": 1.0, "sigma_axes": []}
    parameter_choices = {"method": ("exact", "approximate")}
    parameter_ranges = {"sigma": _SAMPLE_SIGMA}
    parameter_help = {
        "method": "Exact uses Gaussian smoothing and finite differences. Approximate uses boxes.",
        "sigma": "Gaussian scale in pixels. Approximate mode needs a scalar of at least 3.",
        "sigma_axes": "Optional X and Y Gaussian scales for exact mode. Empty uses Sigma.",
    }
    input_help = {
        "image": "Finite grayscale or RGB/BGR(A) image. Integer inputs use scikit-image scaling.",
        "mask": "Compute on the full image, then zero the determinant outside the mask.",
        "region": "Zero the determinant outside the region and any wired mask.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _sigma(p, 2, _SAMPLE_SIGMA)
        if p["method"] == "approximate":
            if p["sigma_axes"]:
                raise ValidationError("Approximate mode needs a scalar sigma", "sigma_axes")
            if float(p["sigma"]) < 3:
                raise ValidationError("Approximate mode requires sigma of at least 3", "sigma")

    def process(self, inputs):
        source = inputs["image"]
        p = self.parameters
        samples = _color_samples(source, _image_samples(source))
        mask = selection_mask(inputs, source)
        gray = _luminance(source, _float_samples(samples))
        sigma = _sigma(p, 2, _SAMPLE_SIGMA)
        response = _feature_module().hessian_matrix_det(
            gray,
            sigma=tuple(reversed(sigma)) if p["sigma_axes"] else sigma[0],
            approximate=p["method"] == "approximate",
        )
        if mask is not None:
            response[mask == 0] = 0
        graphics = (
            {"Signed determinant": _signed_preview(response)} if self.generate_graphics else {}
        )
        return Result({"response": ImageArray(response, "gray")}, graphics=graphics)


class VolumeHessianDeterminant(Block):
    type_id, title = "skimage.hessian_matrix_det_volume", "Volume Hessian determinant"
    category = block_type = "Inspection"
    subtype = "Features"
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("response", "sitk"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = preview_safe = True
    defaults = {
        "sigma": 1.0,
        "sigma_axes": [],
        "sigma_units": "voxels",
        "derivative_units": "voxels",
    }
    parameter_choices = {
        "sigma_units": ("voxels", "physical"),
        "derivative_units": ("voxels", "physical"),
    }
    parameter_ranges = {"sigma": _PHYSICAL_SIGMA}
    parameter_help = {
        "sigma": "Gaussian scale in the selected sigma units.",
        "sigma_axes": "Optional X, Y and Z Gaussian scales. Empty uses Sigma.",
        "sigma_units": "Use voxel counts or convert a physical scale using the image spacing.",
        "derivative_units": "Report curvature in voxel or physical coordinates.",
    }
    input_help = {
        "image": "Scalar 3D SimpleITK image. Integer samples use scikit-image intensity scaling.",
        "mask": "Optional nonzero mask on the same physical grid. Outside samples become zero.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        limits = _PHYSICAL_SIGMA if p["sigma_units"] == "physical" else _SAMPLE_SIGMA
        scales = _sigma(p, 3, limits)
        if p["sigma_units"] == "voxels" and not p["sigma_axes"]:
            _SAMPLE_SIGMA.check(scales[0], "Sigma", "sigma")

    def process(self, inputs):
        p = self.parameters
        source = require_medical(inputs["image"])
        size = source.GetSize()
        if (
            len(size) != 3
            or source.GetNumberOfComponentsPerPixel() != 1
            or "vector" in source.GetPixelIDTypeAsString().lower()
            or min(size) < 3
            or np.prod(size, dtype=np.int64) > 1_000_000
        ):
            raise ValidationError(
                "Use a scalar 3D volume with at most 1M voxels and axes of 3 or more"
            )
        sitk = sitk_module()
        spacing = np.asarray(source.GetSpacing())
        limits = _PHYSICAL_SIGMA if p["sigma_units"] == "physical" else _SAMPLE_SIGMA
        sigma = np.asarray(_sigma(p, 3, limits))
        if p["sigma_units"] == "physical":
            with np.errstate(over="ignore"):
                sigma = sigma / spacing
            if not np.all((sigma >= 0.1) & (sigma <= 64)):
                raise ValidationError(
                    "Physical sigma must map to 0.1–64 voxels on each axis", "sigma"
                )
        selected = None
        if "mask" in inputs:
            mask = require_medical(inputs["mask"])
            if (
                mask.GetNumberOfComponentsPerPixel() != 1
                or "vector" in mask.GetPixelIDTypeAsString().lower()
                or not same_geometry(source, mask)
            ):
                raise ValidationError(
                    "Volume mask must be scalar and share the physical image grid"
                )
            selected = sitk.GetArrayViewFromImage(mask)
            if not np.isfinite(selected).all():
                raise ValidationError("Volume mask samples must be finite")
        values = _float_samples(sitk.GetArrayViewFromImage(source))
        if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e12:
            raise ValidationError("Volume samples must be finite and within ±1e12")
        response = _feature_module().hessian_matrix_det(
            values, sigma=sigma[::-1], approximate=False
        )
        if p["derivative_units"] == "physical":
            # det(J^-T H J^-1) = det(H) / det(J)^2 for the voxel-to-physical Jacobian.
            direction = np.asarray(source.GetDirection()).reshape(3, 3)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                divisor = (np.linalg.det(direction) * np.prod(spacing)) ** 2
            if not np.isfinite(divisor) or divisor <= 0:
                raise ValidationError("Volume spacing exceeds the physical determinant range")
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                response /= divisor
            if not np.isfinite(response).all():
                raise ValidationError("The physical determinant exceeds the working range")
        if selected is not None:
            response[selected == 0] = 0
        native = sitk.GetImageFromArray(response)
        native.CopyInformation(source)
        return Result(
            {
                "response": MedicalImage(native, self.input_payloads["image"].copy()),
                "info": {
                    "sigma_voxels_xyz": sigma.tolist(),
                    "derivative_units": p["derivative_units"],
                },
            }
        )
