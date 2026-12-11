"""Fit an N4 bias field and correct the full-resolution medical image."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)

_MAX_FIT_VOXELS = 4_000_000
_MAX_VOXEL_ITERATIONS = 200_000_000
_MAX_CONTROL_POINTS = 262_144
_FLOAT32 = np.finfo(np.float32)


def _integer_list(values, field, min_length, max_length, minimum, maximum):
    if (
        not isinstance(values, list)
        or not min_length <= len(values) <= max_length
        or any(type(v) is not int or not minimum <= v <= maximum for v in values)
    ):
        raise ValidationError(
            f"Use {min_length} to {max_length} whole values from {minimum} to {maximum}", field
        )


def _axis_values(values, dimension, field):
    if len(values) == 1:
        return values * dimension
    if len(values) != dimension:
        raise ValidationError("Use one value or one per image axis", field)
    return values


class MedicalN4BiasCorrection(Block):
    type_id, title = "sitk.n4_bias_correction", "Medical N4 bias correction"
    category, block_type, subtype = "SimpleITK", "Image processing", "Processing"
    description = "Estimate a smooth multiplicative bias and correct scalar 2D or 3D intensities."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image", "sitk"),
        Port("bias", "sitk"),
        Port("fit_mask", "sitk"),
        Port("info", "data"),
    )
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "shrink_xyz": [2],
        "iterations_per_level": [30, 20, 10],
        "convergence_threshold": 0.001,
        "control_points_xyz": [4],
        "spline_order": 3,
        "histogram_bins": 200,
        "bias_field_fwhm": 0.15,
        "wiener_filter_noise": 0.01,
        "automatic_mask": "positive",
        "mask_rule": "nonzero",
        "mask_value": 1,
        "input_alignment": "same_ticket",
        "work_units": 0,
    }
    parameter_choices = {
        "automatic_mask": ("positive", "otsu"),
        "mask_rule": ("nonzero", "equals"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {
        "convergence_threshold": NumericRange(0.0, 1.0),
        "spline_order": NumericRange(1, 5, whole=True),
        "histogram_bins": NumericRange(16, 512, whole=True),
        "bias_field_fwhm": NumericRange(float(_FLOAT32.tiny), float(_FLOAT32.max)),
        "wiener_filter_noise": NumericRange(float(_FLOAT32.tiny), float(_FLOAT32.max)),
        "work_units": NumericRange(0, 8, whole=True),
    }
    parameter_help = {
        "shrink_xyz": "Fit on a smaller grid. Use one factor or one per native axis.",
        "iterations_per_level": "Iteration limit for each native B-spline fitting level.",
        "convergence_threshold": "Advance a fitting level when the native convergence is small.",
        "control_points_xyz": "Initial B-spline control points, one value or one per native axis.",
        "spline_order": "Order of the fitted B-spline.",
        "histogram_bins": "Bins used for native histogram sharpening.",
        "bias_field_fwhm": "Width of the native Gaussian deconvolution kernel.",
        "wiener_filter_noise": "Noise term for the native Wiener deconvolution.",
        "automatic_mask": "Without a wired mask, use positive voxels or Otsu foreground.",
        "mask_rule": "With a wired mask, select nonzero values or one exact integer label.",
        "mask_value": "Exact integer label used by the Equals rule.",
        "input_alignment": "Match the mask grid. Same ticket mode also matches known tickets.",
        "work_units": "Native work units for the fitting filter. Zero uses the runtime default.",
    }
    input_help = {
        "image": "Scalar medical intensities. Only positive samples are used for the fit.",
        "mask": "Optional scalar integer mask on the image's physical grid.",
    }
    output_help = {
        "image": "Float32 corrected intensities at the original spacing and size.",
        "bias": "Float32 multiplicative bias field. Divide input intensities by this field.",
        "fit_mask": "UInt8 positive fitting region at original resolution before shrink.",
        "info": "Fit grid, mask counts, bias range and observed convergence for each level.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _integer_list(p["shrink_xyz"], "shrink_xyz", 1, 3, 1, 16)
        _integer_list(p["iterations_per_level"], "iterations_per_level", 1, 5, 1, 200)
        order = int(p["spline_order"])
        _integer_list(p["control_points_xyz"], "control_points_xyz", 1, 3, order + 1, 32)
        mask_id = p["mask_value"]
        if type(mask_id) is not int or not -(2**63) <= mask_id < 2**64:
            raise ValidationError("Use an integer label ID for the mask value", "mask_value")

    def _fit_mask(self, sitk, image, inputs):
        p = self.parameters
        positive = sitk.GetArrayViewFromImage(image) > 0
        if "mask" in inputs:
            native = aligned_medical_input(self, image, inputs, "mask")
            require_integer_labels(native, "mask")
            mask = sitk.GetArrayViewFromImage(native)
            if p["mask_rule"] == "equals":
                label = p["mask_value"]
                limits = np.iinfo(mask.dtype)
                if not limits.min <= label <= limits.max:
                    raise ValidationError("Mask value must fit the mask pixel type", "mask_value")
                positive &= mask == label
            else:
                positive &= mask != 0
            source = "input"
        elif p["automatic_mask"] == "otsu":
            otsu = sitk.OtsuThreshold(image, 0, 1, 200)
            positive &= sitk.GetArrayViewFromImage(otsu) != 0
            source = "otsu"
        else:
            source = "positive"
        mask = sitk.GetImageFromArray(positive.astype(np.uint8))
        mask.CopyInformation(image)
        return mask, int(np.count_nonzero(positive)), source

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        if self._cancelled():
            raise InterruptedError("N4 bias correction stopped")
        native = require_medical(inputs["image"])
        if native.GetPixelIDTypeAsString().startswith("vector"):
            raise ValidationError("Use a scalar medical image", "image")
        source = sitk.GetArrayViewFromImage(native)
        limit = float(_FLOAT32.max)
        if not -limit <= float(source.min()) <= float(source.max()) <= limit:
            raise ValidationError("N4 needs finite intensities within the Float32 range", "image")
        image = (
            native
            if native.GetPixelID() == sitk.sitkFloat32
            else sitk.Cast(native, sitk.sitkFloat32)
        )
        dimension = image.GetDimension()
        shrink = _axis_values(p["shrink_xyz"], dimension, "shrink_xyz")
        iterations = p["iterations_per_level"]
        control = _axis_values(p["control_points_xyz"], dimension, "control_points_xyz")
        order = int(p["spline_order"])
        lattice = [(n - order) * 2 ** (len(iterations) - 1) + order for n in control]
        if math.prod(lattice) > _MAX_CONTROL_POINTS:
            raise ValidationError("Refined control grid is too large", "control_points_xyz")
        fit_size = [size // factor for size, factor in zip(image.GetSize(), shrink, strict=True)]
        if min(fit_size) < 2:
            raise ValidationError("Fit grid requires at least two samples per axis", "shrink_xyz")
        voxels = math.prod(fit_size)
        if voxels > _MAX_FIT_VOXELS or voxels * sum(iterations) > _MAX_VOXEL_ITERATIONS:
            raise ValidationError(
                "N4 fit budget exceeded; increase shrink or reduce iterations", "shrink_xyz"
            )

        mask, mask_count, mask_source = self._fit_mask(sitk, image, inputs)
        if any(factor > 1 for factor in shrink):
            reduced = sitk.Shrink(image, shrink)
            reduced_mask = sitk.Shrink(mask, shrink)
        else:
            reduced, reduced_mask = image, mask
        masked_samples = sitk.GetArrayViewFromImage(reduced)[
            sitk.GetArrayViewFromImage(reduced_mask) != 0
        ]
        fit_count = masked_samples.size
        if fit_count < 2 or masked_samples.min() == masked_samples.max():
            raise ValidationError(
                "N4 needs varying positive intensities in the shrunk mask", "mask", "shrink_xyz"
            )

        operator = sitk.N4BiasFieldCorrectionImageFilter()
        if p["work_units"]:
            operator.SetNumberOfWorkUnits(int(p["work_units"]))
        operator.SetMaximumNumberOfIterations(iterations)
        convergence_threshold = float(p["convergence_threshold"])
        operator.SetConvergenceThreshold(convergence_threshold)
        operator.SetSplineOrder(order)
        operator.SetNumberOfControlPoints(control)
        operator.SetNumberOfHistogramBins(int(p["histogram_bins"]))
        operator.SetBiasFieldFullWidthAtHalfMaximum(float(p["bias_field_fwhm"]))
        operator.SetWienerFilterNoise(float(p["wiener_filter_noise"]))
        operator.SetUseMaskLabel(True)
        operator.SetMaskLabel(1)
        levels = {}

        def record_iteration():
            if self._cancelled():
                operator.Abort()
                return
            level = operator.GetCurrentLevel()
            measurement = float(operator.GetCurrentConvergenceMeasurement())
            levels[level] = {
                "level": level + 1,
                "iterations": operator.GetElapsedIterations(),
                "convergence": measurement,
                "converged": measurement <= convergence_threshold,
            }

        operator.AddCommand(sitk.sitkIterationEvent, record_iteration)
        try:
            operator.Execute(reduced, reduced_mask)
        finally:
            operator.RemoveAllCommands()
        if self._cancelled():
            raise InterruptedError("N4 bias correction stopped")
        if len(levels) != len(iterations) or any(
            not math.isfinite(row["convergence"]) for row in levels.values()
        ):
            raise ValidationError(
                "N4 did not return a finite convergence report for each level", "image"
            )
        log_bias = operator.GetLogBiasFieldAsImage(image)
        bias = sitk.Exp(log_bias)
        gain = sitk.GetArrayViewFromImage(bias)
        low, high = float(gain.min()), float(gain.max())
        if not 0 < low <= high <= limit:
            raise ValidationError("N4 returned an invalid bias field", "image")
        corrected = sitk.Divide(image, bias)
        samples = sitk.GetArrayViewFromImage(corrected)
        if not -limit <= float(samples.min()) <= float(samples.max()) <= limit:
            raise ValidationError("Corrected samples exceed the finite Float32 range", "image")

        grid = image_metadata(native)
        outputs = {}
        for name, result in (("image", corrected), ("bias", bias), ("fit_mask", mask)):
            set_information(result, grid)
            outputs[name] = MedicalImage(result, self.input_payloads["image"])
        outputs["info"] = {
            "mask_source": mask_source,
            "mask_samples": mask_count,
            "fit_samples": fit_count,
            "fit_size_xyz": list(reduced.GetSize()),
            "bias_range": [low, high],
            "levels": list(levels.values()),
        }
        return Result(
            outputs,
            payloads={"info": {}},
            message=f"Fit N4 bias from {fit_count} voxels at {len(levels)} levels",
        )
