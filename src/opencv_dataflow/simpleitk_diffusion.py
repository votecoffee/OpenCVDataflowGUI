"""Native anisotropic diffusion with explicit physical-grid time-step limits."""

import math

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

_FILTERS = {
    "gradient": "GradientAnisotropicDiffusionImageFilter",
    "curvature": "CurvatureAnisotropicDiffusionImageFilter",
}
_MAX_VOXEL_ITERATIONS = 200_000_000
_POSITIVE = NumericRange(math.nextafter(0.0, 1.0))


def _floating_input(sitk, image):
    if image.GetPixelIDTypeAsString().startswith("vector"):
        raise ValidationError("Anisotropic diffusion needs a scalar medical image", "image")
    values = sitk.GetArrayViewFromImage(image)
    low, high = values.min(), values.max()
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValidationError("Anisotropic diffusion needs finite input intensities", "image")
    wide_integer = values.dtype.kind in "iu" and values.dtype.itemsize >= 4
    if wide_integer and (int(low) < -(2**53) or int(high) > 2**53):
        raise ValidationError("Use integer intensities within ±2^53 for exact conversion", "image")
    pixel_id = sitk.sitkFloat64 if wide_integer or values.dtype == np.float64 else sitk.sitkFloat32
    return image if image.GetPixelID() == pixel_id else sitk.Cast(image, pixel_id)


class MedicalAnisotropicDiffusion(Block):
    type_id, title = "sitk.anisotropic_diffusion", "Medical anisotropic diffusion"
    category, block_type, subtype = "SimpleITK", "Image processing", "Processing"
    description = "Smooth scalar medical intensities with gradient or curvature diffusion."
    inputs = (
        Port("image", "sitk"),
        Port("output_mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "method": "gradient",
        "iterations": 5,
        "conductance": 3.0,
        "conductance_update_interval": 1,
        "spacing_mode": "physical",
        "time_step_mode": "automatic",
        "time_step": 0.05,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "method": tuple(_FILTERS),
        "spacing_mode": ("physical", "voxel"),
        "time_step_mode": ("automatic", "explicit"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {
        "iterations": NumericRange(1, 200, whole=True),
        "conductance": _POSITIVE,
        "conductance_update_interval": NumericRange(1, 200, whole=True),
        "time_step": _POSITIVE,
    }
    parameter_help = {
        "method": "Choose gradient-magnitude or curvature-driven anisotropic diffusion.",
        "iterations": "Number of diffusion updates.",
        "conductance": "Native sensitivity to intensity gradients. Larger values diffuse more.",
        "conductance_update_interval": "Number of iterations between conductance scale updates.",
        "spacing_mode": "Use physical spacing, or treat all axes as unit voxels during filtering.",
        "time_step_mode": "Automatically use the ITK time-step bound or enter a smaller step.",
        "time_step": "Explicit positive step, at or below the limit for this grid and method.",
        "input_alignment": "Match the mask grid. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "image": "Scalar 2D or 3D medical image on its calibrated grid.",
        "output_mask": "Apply filtered values at nonzero voxels after full-image diffusion.",
    }
    output_help = {
        "image": "Smoothed Float32 or Float64 image on the original physical grid.",
        "info": "Effective step, working spacing, mask use and native filter settings.",
    }

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        source = require_medical(inputs["image"])
        image = _floating_input(sitk, source)
        iterations = int(p["iterations"])
        if image.GetNumberOfPixels() * iterations > _MAX_VOXEL_ITERATIONS:
            raise ValidationError(
                "Diffusion work budget exceeded; reduce iterations or crop", "iterations"
            )
        mask = None
        if "output_mask" in inputs:
            native_mask = aligned_medical_input(self, source, inputs, "output_mask")
            require_integer_labels(native_mask, "output_mask")
            mask = sitk.GetArrayViewFromImage(native_mask) != 0

        dimension, method = image.GetDimension(), p["method"]
        working = image
        if p["spacing_mode"] == "voxel":
            working = sitk.Image(image)
            working.SetSpacing([1.0] * dimension)
        spacing = working.GetSpacing()
        # ITK's shared warning uses the smallest spacing. Curvature also checks the unit-grid bound.
        minimum_spacing = min(spacing)
        if method == "curvature":
            minimum_spacing = min(minimum_spacing, 1.0)
        limit = minimum_spacing / 2 ** (dimension + 1)
        step = limit if p["time_step_mode"] == "automatic" else float(p["time_step"])
        if not 0 < step <= limit:
            raise ValidationError(
                f"Time step must be positive and at most {limit:.8g} for this grid and method",
                "time_step",
            )

        conductance = float(p["conductance"])
        interval = int(p["conductance_update_interval"])
        operator = getattr(sitk, _FILTERS[method])()
        operator.SetNumberOfIterations(iterations)
        operator.SetConductanceParameter(conductance)
        operator.SetConductanceScalingUpdateInterval(interval)
        operator.SetTimeStep(step)
        output = operator.Execute(working)
        filtered = sitk.GetArrayViewFromImage(output)
        if not math.isfinite(filtered.min()) or not math.isfinite(filtered.max()):
            raise ValidationError(
                "Diffusion produced nonfinite intensities", "time_step", "conductance"
            )
        if mask is not None:
            selected = np.where(mask, filtered, sitk.GetArrayViewFromImage(image))
            output = sitk.GetImageFromArray(selected)
        set_information(output, image_metadata(source))
        info = {
            "method": method,
            "iterations": iterations,
            "conductance": conductance,
            "conductance_update_interval": interval,
            "spacing_mode": p["spacing_mode"],
            "working_spacing_xyz": list(spacing),
            "time_step": step,
            "time_step_limit": limit,
            "filtered_voxels": int(np.count_nonzero(mask)) if mask is not None else filtered.size,
        }
        return Result(
            {"image": MedicalImage(output, self.input_payloads["image"]), "info": info},
            payloads={"info": {}},
            message=f"{method.capitalize()} diffusion, {iterations} iterations at step {step:.6g}",
        )
