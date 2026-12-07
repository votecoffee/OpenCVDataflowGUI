"""Register scalar medical images in physical coordinates using a translation."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import (
    MedicalImage,
    geometry,
    medical_coordinate_rows,
    medical_float_input,
    require_medical,
    sitk_module,
)
from .simpleitk_label_data import aligned_medical_input, require_integer_labels

_METRICS = ("mean_squares", "correlation", "mattes_mi")
_INTERPOLATION = {"linear": "sitkLinear", "bspline": "sitkBSpline"}
_SAMPLING = {"all": "NONE", "regular": "REGULAR", "random": "RANDOM"}
_ESTIMATION = {"never": "Never", "once": "Once", "each_iteration": "EachIteration"}
_MIN_POSITIVE = math.nextafter(0.0, 1.0)
_MAX_METRIC_VOXELS = 8_000_000
_MAX_SAMPLE_ITERATIONS = 200_000_000


def _physical_center(image):
    center = [(size - 1) / 2 for size in image.GetSize()]
    return np.asarray(image.TransformContinuousIndexToPhysicalPoint(center))


class MedicalTranslationRegistration(Block):
    type_id, title = "sitk.register_translation", "Register medical translation"
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
    description = "Estimate the physical shift from a fixed medical image to a moving image."
    inputs = (
        Port("fixed", "sitk"),
        Port("moving", "sitk"),
        Port("fixed_mask", "sitk", required=False, required_when_connected=True),
        Port("moving_mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image", "sitk"),
        Port("transform", "data"),
        Port("offset_xyz", "data"),
        Port("info", "data"),
    )
    payload_reference = "moving"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "initialization": "geometry_centers",
        "initial_offset_xyz": [],
        "metric": "mean_squares",
        "histogram_bins": 40,
        "sampling": "all",
        "sampling_fraction": 0.25,
        "sampling_seed": 1,
        "interpolation": "linear",
        "learning_rate": 1.0,
        "min_step": 0.001,
        "iterations": 100,
        "relaxation_factor": 0.5,
        "gradient_tolerance": 0.000001,
        "learning_rate_estimation": "never",
        "maximum_step": 0.0,
        "outside_value": 0.0,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "initialization": ("geometry_centers", "explicit_offset"),
        "metric": _METRICS,
        "sampling": tuple(_SAMPLING),
        "interpolation": tuple(_INTERPOLATION),
        "learning_rate_estimation": tuple(_ESTIMATION),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {
        "histogram_bins": NumericRange(8, 256, whole=True),
        "sampling_fraction": NumericRange(_MIN_POSITIVE, 1.0),
        "sampling_seed": NumericRange(1, 2**32 - 1, whole=True),
        "learning_rate": NumericRange(_MIN_POSITIVE),
        "min_step": NumericRange(_MIN_POSITIVE),
        "iterations": NumericRange(1, 1000, whole=True),
        "relaxation_factor": NumericRange(_MIN_POSITIVE, math.nextafter(1.0, 0.0)),
        "gradient_tolerance": NumericRange(0.0),
        "maximum_step": NumericRange(0.0),
        "outside_value": NumericRange(),
    }
    parameter_help = {
        "initialization": "Match the physical grid centers or use a specified starting offset.",
        "initial_offset_xyz": "Starting fixed-to-moving XY or XYZ offset. Empty starts at zero.",
        "metric": "Choose mean squares, correlation or Mattes mutual information.",
        "histogram_bins": "Histogram bin count for Mattes mutual information.",
        "sampling": "All voxel centers, regular sampling or seeded random sampling.",
        "sampling_fraction": "Fraction used with regular or random sampling.",
        "sampling_seed": "Seed used with regular or random sampling.",
        "interpolation": "Interpolator used for metric evaluation and final intensity resampling.",
        "learning_rate": "Starting optimizer step size.",
        "min_step": "Stop when the optimizer step becomes smaller than this value.",
        "iterations": "Maximum optimizer iterations at the current resolution.",
        "relaxation_factor": "Factor used to reduce the step when the search direction changes.",
        "gradient_tolerance": "Stop when the gradient magnitude is below this value.",
        "learning_rate_estimation": "When the native optimizer estimates the learning rate.",
        "maximum_step": "Maximum estimated step in physical units. Zero uses the native estimate.",
        "outside_value": "Intensity written outside the moving image after resampling.",
        "input_alignment": "Match each mask grid and, in same ticket mode, its image ticket.",
    }
    input_help = {
        "fixed": "Reference intensities. Defines the physical output grid.",
        "moving": "Intensities to align. Its ticket identifies the result.",
        "fixed_mask": "Optional nonzero integer mask on the fixed image grid.",
        "moving_mask": "Optional nonzero integer mask on the moving image grid.",
    }
    output_help = {
        "image": "Aligned moving intensities on the fixed image grid.",
        "transform": "Homogeneous fixed-to-moving matrix for the Resample transform input.",
        "offset_xyz": "Physical fixed-to-moving XY or XYZ offset.",
        "info": "Transform direction, grids, metrics, valid points and native stop condition.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        offset = p["initial_offset_xyz"]
        if offset != []:
            medical_coordinate_rows([offset], "initial_offset_xyz")
        if p["learning_rate_estimation"] == "never" and float(p["min_step"]) > float(
            p["learning_rate"]
        ):
            raise ValidationError("Minimum step must not exceed the learning rate", "min_step")

    def _metric_mask(self, sitk, image, inputs, side):
        values = sitk.GetArrayViewFromImage(image)
        port = f"{side}_mask"
        mask = None
        if port in inputs:
            native = aligned_medical_input(self, image, inputs, port, reference_name=side)
            require_integer_labels(native, port)
            selection = sitk.GetArrayViewFromImage(native) != 0
            values = values[selection]
            mask = sitk.GetImageFromArray(selection.astype(np.uint8))
            mask.CopyInformation(image)
        if values.size < 2 or values.min() == values.max():
            raise ValidationError(
                f"{side.capitalize()} registration region needs varying intensities", side, port
            )
        return mask

    def _fit(self, sitk, fixed, moving, masks, initial):
        p = self.parameters
        operator = sitk.ImageRegistrationMethod()
        metric = p["metric"]
        if metric == "mean_squares":
            operator.SetMetricAsMeanSquares()
        elif metric == "correlation":
            operator.SetMetricAsCorrelation()
        else:
            operator.SetMetricAsMattesMutualInformation(int(p["histogram_bins"]))
        sampling = p["sampling"]
        operator.SetMetricSamplingStrategy(getattr(operator, _SAMPLING[sampling]))
        if sampling != "all":
            operator.SetMetricSamplingPercentage(
                float(p["sampling_fraction"]), int(p["sampling_seed"])
            )
        fixed_mask, moving_mask = masks
        if fixed_mask is not None:
            operator.SetMetricFixedMask(fixed_mask)
        if moving_mask is not None:
            operator.SetMetricMovingMask(moving_mask)
        operator.SetInterpolator(getattr(sitk, _INTERPOLATION[p["interpolation"]]))
        if p["learning_rate_estimation"] != "never":
            operator.SetOptimizerScalesFromPhysicalShift()
        operator.SetOptimizerAsRegularStepGradientDescent(
            float(p["learning_rate"]),
            float(p["min_step"]),
            int(p["iterations"]),
            float(p["relaxation_factor"]),
            float(p["gradient_tolerance"]),
            getattr(operator, _ESTIMATION[p["learning_rate_estimation"]]),
            float(p["maximum_step"]),
        )
        operator.SetInitialTransform(sitk.TranslationTransform(fixed.GetDimension(), initial), True)
        first_metric = None
        updates = 0

        def record_iteration():
            nonlocal first_metric, updates
            if updates == 0:
                first_metric = float(operator.GetMetricValue())
            updates += 1

        operator.AddCommand(sitk.sitkIterationEvent, record_iteration)
        transform = operator.Execute(fixed, moving)
        operator.RemoveAllCommands()
        value = float(operator.GetMetricValue())
        points = int(operator.GetMetricNumberOfValidPoints())
        if not points or not math.isfinite(value):
            raise ValidationError(
                "Registration found no finite metric on overlapping points", "fixed", "moving"
            )
        if first_metric is not None and not math.isfinite(first_metric):
            raise ValidationError(
                "Registration started with a nonfinite metric", "initial_offset_xyz"
            )
        return transform, {
            "metric": metric,
            "initial_metric": first_metric,
            "metric_value": value,
            "metric_valid_points": points,
            "iterations": updates,
            "stop_condition": operator.GetOptimizerStopConditionDescription(),
        }

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        fixed = require_medical(inputs["fixed"])
        moving = require_medical(inputs["moving"])
        dimension = fixed.GetDimension()
        if moving.GetDimension() != dimension:
            raise ValidationError(
                "Fixed and moving images must have the same dimension", "fixed", "moving"
            )
        minimum_axis_size = 4 if p["interpolation"] == "bspline" else 2
        if min((*fixed.GetSize(), *moving.GetSize())) < minimum_axis_size:
            raise ValidationError(
                f"Registration needs at least {minimum_axis_size} voxels on each axis",
                "fixed",
                "moving",
            )
        fraction = 1.0 if p["sampling"] == "all" else float(p["sampling_fraction"])
        nominal_samples = fixed.GetNumberOfPixels() * fraction
        if nominal_samples < 1:
            raise ValidationError(
                "Sampling fraction selects fewer than one nominal voxel", "sampling_fraction"
            )
        samples = math.ceil(nominal_samples)
        if (
            max(fixed.GetNumberOfPixels(), moving.GetNumberOfPixels()) > _MAX_METRIC_VOXELS
            or samples * int(p["iterations"]) > _MAX_SAMPLE_ITERATIONS
        ):
            raise ValidationError(
                "Registration work budget exceeded; crop or reduce sampling or iterations"
            )

        fixed = medical_float_input(sitk, fixed)
        moving = medical_float_input(sitk, moving)
        if fixed.GetPixelID() != moving.GetPixelID():
            fixed, moving = (sitk.Cast(im, sitk.sitkFloat64) for im in (fixed, moving))
        masks = tuple(
            self._metric_mask(sitk, im, inputs, side)
            for side, im in (("fixed", fixed), ("moving", moving))
        )
        if p["initialization"] == "geometry_centers":
            initial = (_physical_center(moving) - _physical_center(fixed)).tolist()
        else:
            initial = p["initial_offset_xyz"] or [0.0] * dimension
            if len(initial) != dimension:
                raise ValidationError(
                    "Initial offset dimension must match the images", "initial_offset_xyz"
                )
        if not np.isfinite(initial).all():
            raise ValidationError("Initial offset must be finite", "initial_offset_xyz")
        transform, info = self._fit(sitk, fixed, moving, masks, initial)
        offset = list(transform.GetParameters())
        if len(offset) != dimension or not np.isfinite(offset).all():
            raise ValidationError("Registration returned an invalid translation")
        matrix = np.eye(dimension + 1)
        matrix[:-1, -1] = offset
        outside = float(p["outside_value"])
        if moving.GetPixelID() == sitk.sitkFloat32 and abs(outside) > np.finfo(np.float32).max:
            raise ValidationError("Outside value must fit the aligned image type", "outside_value")
        output = sitk.Resample(
            moving,
            fixed,
            transform,
            getattr(sitk, _INTERPOLATION[p["interpolation"]]),
            outside,
            moving.GetPixelID(),
        )
        pixels = sitk.GetArrayViewFromImage(output)
        if not math.isfinite(pixels.min()) or not math.isfinite(pixels.max()):
            raise ValidationError("Aligned image contains nonfinite intensities", "moving")
        payload = {
            key: value
            for key, value in self.input_payloads["moving"].items()
            if key not in ("spatial", "simpleitk", "pyramid")
        }
        info.update(
            transform_direction="fixed_to_moving",
            fixed_grid=geometry(fixed),
            moving_grid=geometry(moving),
            initial_offset_xyz=initial,
            sampling=p["sampling"],
            sampling_fraction=fraction,
            sampling_seed=int(p["sampling_seed"]),
        )
        return Result(
            {
                "image": MedicalImage(output, payload),
                "transform": matrix.tolist(),
                "offset_xyz": offset,
                "info": info,
            },
            payloads={name: payload for name in ("image", "transform", "offset_xyz", "info")},
            message=(
                f"Estimated translation in {info['iterations']} iterations "
                f"with {info['metric_valid_points']} points"
            ),
        )
