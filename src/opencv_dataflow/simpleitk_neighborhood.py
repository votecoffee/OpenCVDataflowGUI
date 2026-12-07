"""Calibrated medical median and bilateral neighborhood filters."""

import math
from abc import ABC, abstractmethod

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)
from .simpleitk_label_data import aligned_medical_input, require_integer_labels

_MAX_RADIUS = 64
_MAX_WORK = 500_000_000
# A Gaussian scale is squared for the range kernel and cubed for the 3D spatial normalization.
_BILATERAL_SIGMA = NumericRange(1e-100, 1e100)
_ALIGNMENT_HELP = "Match the mask grid. Same ticket mode also matches known tickets."
_ALIGNMENT_CHOICES = ("same_ticket", "physical_grid")


def parse_medical_radii(value, units):
    if (
        not isinstance(value, list)
        or len(value) not in (1, 2, 3)
        or any(type(v) not in (int, float) or not 0 <= v <= np.finfo(np.float64).max for v in value)
    ):
        raise ValidationError("Supply one, two or three finite nonnegative radii", "radius_xyz")
    if units == "voxel" and any(v > _MAX_RADIUS or v != int(v) for v in value):
        raise ValidationError(
            f"Voxel radii must be whole numbers up to {_MAX_RADIUS}", "radius_xyz"
        )
    return np.asarray(value, np.float64)


def medical_radius_extent(radius, spacing, units):
    radii = parse_medical_radii(radius, units)
    if radii.size == 1:
        radii = np.repeat(radii, len(spacing))
    if radii.size != len(spacing):
        raise ValidationError(
            "Radius must have one value or match the image dimension", "radius_xyz"
        )
    with np.errstate(over="ignore"):
        steps = np.nextafter(radii / spacing, np.inf) if units == "physical" else radii
    if not np.isfinite(steps).all() or np.any(np.floor(steps) > _MAX_RADIUS):
        raise ValidationError(f"Effective radii must not exceed {_MAX_RADIUS} voxels", "radius_xyz")
    return radii, np.floor(steps).astype(int)


def _check_neighborhood(size, radii, field):
    if size * math.prod(2 * int(radius) + 1 for radius in radii) > _MAX_WORK:
        raise ValidationError("Neighborhood work limit exceeded; reduce radius or crop", field)


class _MedicalNeighborhoodFilter(Block, ABC):
    category, block_type, subtype = "SimpleITK", "Image processing", "Processing"
    inputs = (
        Port("image", "sitk"),
        Port("output_mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    input_help = {
        "image": "Scalar 2D or 3D medical image on its native grid.",
        "output_mask": "Write filtered values at nonzero voxels after filtering the whole image.",
    }
    output_help = {"image": "Smoothed image on the original physical grid."}

    @abstractmethod
    def _filter(self, sitk, source, values):
        """Return the native filtered image and effective settings."""

    def process(self, inputs):
        sitk = sitk_module()
        source = require_medical(inputs["image"])
        if source.GetPixelIDTypeAsString().startswith("vector"):
            raise ValidationError("Use a scalar medical image", "image")
        values = sitk.GetArrayViewFromImage(source)
        if not math.isfinite(values.min()) or not math.isfinite(values.max()):
            raise ValidationError("Image samples must be finite", "image")
        mask = None
        if "output_mask" in inputs:
            native = aligned_medical_input(self, source, inputs, "output_mask")
            require_integer_labels(native, "output_mask")
            mask = sitk.GetArrayViewFromImage(native) != 0

        output, info = self._filter(sitk, source, values)
        filtered = sitk.GetArrayViewFromImage(output)
        if not math.isfinite(filtered.min()) or not math.isfinite(filtered.max()):
            raise ValidationError("The filter produced nonfinite intensities", "image")
        if mask is not None:
            pixels = np.where(mask, filtered, values.astype(filtered.dtype, copy=False))
            output = sitk.GetImageFromArray(pixels)
        set_information(output, image_metadata(source))
        info["filtered_voxels"] = values.size if mask is None else int(np.count_nonzero(mask))
        info["pixel_type"] = output.GetPixelIDTypeAsString()
        return Result(
            {"image": MedicalImage(output, self.input_payloads["image"]), "info": info},
            payloads={"info": {}},
            message=f"{self.title} applied to {info['filtered_voxels']} voxels",
        )


class MedicalBilateral(_MedicalNeighborhoodFilter):
    type_id, title = "sitk.bilateral", "Medical bilateral smoothing"
    description = "Weight neighbors by physical distance and intensity similarity."
    defaults = {
        "domain_sigma": 1.0,
        "range_sigma": 12.0,
        "range_gaussian_samples": 100,
        "output_type": "source",
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "output_type": ("source", "float32", "float64"),
        "input_alignment": _ALIGNMENT_CHOICES,
    }
    parameter_ranges = {
        "domain_sigma": _BILATERAL_SIGMA,
        "range_sigma": _BILATERAL_SIGMA,
        "range_gaussian_samples": NumericRange(2, 4096, whole=True),
    }
    parameter_help = {
        "domain_sigma": "Gaussian spatial deviation in the grid's physical units.",
        "range_sigma": "Gaussian deviation for intensity differences in source intensity units.",
        "range_gaussian_samples": "Number of samples in the native range-weight lookup table.",
        "output_type": "Keep the source type, or use Float32 or Float64 for fractional results.",
        "input_alignment": _ALIGNMENT_HELP,
    }

    def _filter(self, sitk, source, values):
        p = self.parameters
        domain, intensity = float(p["domain_sigma"]), float(p["range_sigma"])
        # ITK's automatic kernel extends to ceil(2.5 * domain sigma / spacing) along each axis.
        steps = [(2.5 * domain) / step for step in source.GetSpacing()]
        if any(not math.isfinite(step) or step > _MAX_RADIUS for step in steps):
            raise ValidationError(
                f"Bilateral kernel must not exceed {_MAX_RADIUS} voxels per half-axis",
                "domain_sigma",
            )
        radii = [math.ceil(step) for step in steps]
        _check_neighborhood(values.size, radii, "domain_sigma")
        low, high = values.min(), values.max()
        if not math.isfinite(float(high) - float(low)):
            raise ValidationError("Bilateral smoothing needs a finite intensity span", "image")
        if values.dtype.kind in "iu" and (int(low) < -(2**53) or int(high) > 2**53):
            raise ValidationError("Use integers within ±2^53 for bilateral smoothing", "image")
        work = source
        precision = p["output_type"]
        if precision != "source":
            if (
                precision == "float32"
                and max(abs(float(low)), abs(float(high))) > np.finfo(np.float32).max
            ):
                raise ValidationError("Intensities exceed the Float32 range", "output_type")
            work = sitk.Cast(source, getattr(sitk, "sitk" + precision.capitalize()))
        operator = sitk.BilateralImageFilter()
        operator.SetDomainSigma(domain)
        operator.SetRangeSigma(intensity)
        operator.SetNumberOfRangeGaussianSamples(int(p["range_gaussian_samples"]))
        output = operator.Execute(work)
        return output, {
            "domain_sigma": domain,
            "range_sigma": intensity,
            "range_gaussian_samples": int(p["range_gaussian_samples"]),
            "effective_voxel_radius_xyz": radii,
        }


class MedicalMedian(_MedicalNeighborhoodFilter):
    type_id, title = "sitk.median", "Medical median smoothing"
    description = "Apply a median in a rectangular voxel or physical neighborhood."
    defaults = {"radius_xyz": [1], "radius_units": "voxel", "input_alignment": "same_ticket"}
    parameter_choices = {
        "radius_units": ("voxel", "physical"),
        "input_alignment": _ALIGNMENT_CHOICES,
    }
    parameter_help = {
        "radius_xyz": "Enter one radius or one per image axis. Zero leaves that axis unfiltered.",
        "radius_units": "Physical radii round down to whole voxels along each axis.",
        "input_alignment": _ALIGNMENT_HELP,
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        parse_medical_radii(p["radius_xyz"], p["radius_units"])

    def _filter(self, sitk, source, values):
        p = self.parameters
        _, radii = medical_radius_extent(p["radius_xyz"], source.GetSpacing(), p["radius_units"])
        extent = radii.tolist()
        _check_neighborhood(values.size, extent, "radius_xyz")
        output = sitk.Median(source, extent)
        return output, {"radius_units": p["radius_units"], "effective_voxel_radius_xyz": extent}
