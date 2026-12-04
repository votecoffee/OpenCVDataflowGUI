"""Calibrated Gaussian filtering on scalar SimpleITK volumes."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .skimage_histogram_match import _volume_array, _volume_selection
from .skimage_regions import INSTALL
from .skimage_rescale import _storage

_SIGMA_RANGE = NumericRange(0)
_MAX_SIGMA_VOXELS = 512
_MAX_KERNEL_RADIUS = 512
_MAX_KERNEL_SAMPLES = 240_000_000


def _requested_sigma(p):
    values = p["sigma_axes"]
    if isinstance(values, list) and not values:
        return (float(p["sigma"]),) * 3
    if not isinstance(values, list) or len(values) != 3:
        raise ValidationError("Use three sigma values in X, Y, Z order", "sigma_axes")
    return tuple(_SIGMA_RANGE.check(value, "Axis sigma", "sigma_axes") for value in values)


def _kernel(p, spacing, voxel_count):
    requested = np.asarray(_requested_sigma(p), dtype=np.float64)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if p["sigma_units"] == "physical":
            voxels, physical = requested / spacing, requested
        else:
            voxels, physical = requested, requested * spacing
        radii = np.floor(voxels * float(p["truncate"]) + 0.5)
    if not np.isfinite(physical).all() or not np.all(voxels <= _MAX_SIGMA_VOXELS):
        raise ValidationError(
            f"Each sigma must map to at most {_MAX_SIGMA_VOXELS} voxels and finite physical units",
            "sigma",
            "sigma_axes",
        )
    if not np.all(radii <= _MAX_KERNEL_RADIUS):
        raise ValidationError(
            "Reduce sigma or truncation to fit the kernel radius limit",
            "sigma",
            "sigma_axes",
            "truncate",
        )
    radii = np.where(voxels > 1e-15, radii, 0).astype(np.int64)
    work = voxel_count * int(np.sum(2 * radii[radii > 0] + 1))
    if work > _MAX_KERNEL_SAMPLES:
        raise ValidationError("Gaussian filtering exceeds the voxel-kernel work limit")
    return voxels, physical, radii


class VolumeGaussian(Block):
    type_id, title = "skimage.gaussian_volume", "Calibrated volume Gaussian"
    category = block_type = "Image processing"
    subtype = "Filtering"
    description = "Smooth a scalar volume with per-axis Gaussian kernels on its physical grid."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("info", "data"))
    defaults = {
        "sigma": 1.0,
        "sigma_axes": [],
        "sigma_units": "physical",
        "mode": "nearest",
        "cval": 0.0,
        "truncate": 4.0,
        "preserve_range": True,
        "output_depth": "auto",
        "outside_selection": "preserve",
    }
    parameter_choices = {
        "sigma_units": ("physical", "voxels"),
        "mode": ("nearest", "reflect", "constant", "mirror", "wrap"),
        "output_depth": ("auto", "float32", "float64", "source"),
        "outside_selection": ("preserve", "zero"),
    }
    parameter_ranges = {
        "sigma": _SIGMA_RANGE,
        "cval": NumericRange(),
        "truncate": NumericRange(0),
    }
    parameter_help = {
        "sigma": "Standard deviation applied to each source image axis.",
        "sigma_axes": "Optional X, Y, Z deviations. Zero skips smoothing on that axis.",
        "sigma_units": "Physical divides each deviation by its voxel spacing.",
        "mode": "Boundary mode at the outer edges of the volume.",
        "cval": "Constant boundary value in the working intensity range.",
        "truncate": "Kernel radius in standard deviations, rounded to a voxel radius.",
        "preserve_range": "Keep raw intensities. Off uses scikit-image integer normalization.",
        "output_depth": "Auto keeps native float precision. Source rounds and clips raw integers.",
        "outside_selection": "Keep or zero voxels outside the mask in the working intensity range.",
    }
    input_help = {
        "image": "Scalar 3D SimpleITK volume. The physical axes follow its direction matrix.",
        "mask": "Nonzero voxels select the output. Filtering uses neighbors across the full grid.",
    }
    output_help = {
        "image": "Smoothed volume with the source geometry and metadata.",
        "info": "Effective voxel/physical sigma, filter radii, depth and selection counts.",
    }
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _requested_sigma(p)
        if type(p["preserve_range"]) is not bool:
            raise ValidationError("Preserve range must be on or off", "preserve_range")

    def process(self, inputs):
        p = self.parameters
        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        selected = _volume_selection(inputs.get("mask"), source, sitk)
        spacing = np.asarray(source.GetSpacing())
        voxels, physical, radii = _kernel(p, spacing, values.size)
        try:
            from skimage.filters import gaussian
            from skimage.util import img_as_float
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        depth = p["output_depth"]
        if depth == "source" and values.dtype.kind in "iu" and not p["preserve_range"]:
            raise ValidationError(
                "Use floating output for normalized integer intensities",
                "output_depth",
                "preserve_range",
            )
        working = values if p["preserve_range"] else img_as_float(values)
        precision = (
            np.dtype(depth)
            if depth in ("float32", "float64")
            else np.dtype(np.float32 if values.dtype == np.float32 else np.float64)
        )
        output = np.empty(values.shape, dtype=precision)
        with np.errstate(over="ignore", invalid="ignore"):
            gaussian(
                working,
                sigma=tuple(voxels[::-1]),
                mode=p["mode"],
                cval=float(p["cval"]),
                preserve_range=True,
                truncate=float(p["truncate"]),
                out=output,
            )
            if selected is not None:
                output[~selected] = (
                    working[~selected] if p["outside_selection"] == "preserve" else 0
                )
        if not np.isfinite(output).all():
            raise ValidationError("Gaussian output exceeds the working intensity range")
        clipped = 0
        if depth == "source":
            output, clipped = _storage(output, values.dtype)
        native = sitk.GetImageFromArray(output, isVector=False)
        set_information(native, image_metadata(source))
        count = values.size if selected is None else int(np.count_nonzero(selected))
        info = {
            "sigma_units": p["sigma_units"],
            "sigma_voxels_xyz": voxels.tolist(),
            "sigma_physical_xyz": physical.tolist(),
            "radius_voxels_xyz": radii.tolist(),
            "border_mode": p["mode"],
            "cval": float(p["cval"]) if p["mode"] == "constant" else None,
            "truncate": float(p["truncate"]),
            "output_depth": output.dtype.name,
            "preserve_range": p["preserve_range"],
            "selected_voxels": count,
            "storage_clipped": clipped,
        }
        return Result(
            {"image": MedicalImage(native, self.input_payloads["image"]), "info": info},
            message=f"Gaussian smoothing on {count:,} voxels",
        )
