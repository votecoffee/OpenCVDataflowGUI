"""Register scalar medical images using physical fixed-to-moving transforms."""

import math
from abc import ABC, abstractmethod
from time import monotonic

import numpy as np

from .core import Block, Port, Result
from .diagnostics import parameters_snapshot
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .run_profiles import captures
from .simpleitk_affine import medical_affine, medical_affine_transform
from .simpleitk_alignment import (
    aligned_medical_input,
    require_integer_labels,
    require_matching_medical_ticket,
)
from .simpleitk_coordinates import medical_coordinate_rows
from .simpleitk_image import (
    MedicalImage,
    geometry,
    medical_float_input,
    require_medical,
    sitk_module,
)
from .simpleitk_transforms import transform_record

_METRICS = ("mean_squares", "correlation", "mattes_mi")
_INTERPOLATION = {"linear": "sitkLinear", "bspline": "sitkBSpline"}
_SAMPLING = {"all": "NONE", "regular": "REGULAR", "random": "RANDOM"}
_ESTIMATION = {"never": "Never", "once": "Once", "each_iteration": "EachIteration"}
_MIN_POSITIVE = math.nextafter(0.0, 1.0)
_MAX_METRIC_VOXELS = 8_000_000
_MAX_SAMPLE_ITERATIONS = 200_000_000
_MAX_RESOLUTION_LEVELS = 16
_SIGMA_RANGE = NumericRange(0.0)
_FRACTION_RANGE = NumericRange(_MIN_POSITIVE, 1.0)
_PROGRESS_INTERVAL_SECONDS = 0.25


class _RegistrationCancelled(Exception):
    """Internal signal raised outside SimpleITK callbacks."""


def _physical_center(image):
    center = [(size - 1) / 2 for size in image.GetSize()]
    return np.asarray(image.TransformContinuousIndexToPhysicalPoint(center))


def _validate_level_values(values, count, limits, label, field):
    if not isinstance(values, list) or len(values) != count:
        raise ValidationError(f"Supply one {label.lower()} per shrink factor", field)
    for value in values:
        if type(value) not in (int, float):
            raise ValidationError(f"{label} must be numeric", field)
        limits.check(value, label, field)


def _resolution_levels(p, fixed, moving):
    fixed_size = fixed.GetSize()
    moving_size = moving.GetSize()
    minimum_axis_size = 4 if p["interpolation"] == "bspline" or any(p["smoothing_sigmas"]) else 2
    if min((*fixed_size, *moving_size)) < minimum_axis_size:
        raise ValidationError(
            f"Registration needs at least {minimum_axis_size} voxels on each image axis",
            "fixed",
            "moving",
        )
    factors = p["shrink_factors"]
    if any(size // factors[0] < 2 for size in fixed_size):
        raise ValidationError(
            "The coarsest level needs at least two voxels on each fixed-image axis",
            "shrink_factors",
        )
    sampling_field = (
        "sampling_fractions_per_level" if p["sampling_fractions_per_level"] else "sampling_fraction"
    )
    if p["sampling"] == "all":
        fractions = [1.0] * len(factors)
    else:
        fractions = p["sampling_fractions_per_level"] or [p["sampling_fraction"]] * len(factors)
    levels = []
    for index, (factor, sigma, fraction) in enumerate(
        zip(factors, p["smoothing_sigmas"], fractions, strict=True)
    ):
        shrunk_size = [size // factor for size in fixed_size]
        nominal_samples = math.prod(shrunk_size) * float(fraction)
        if nominal_samples < 1:
            raise ValidationError(
                f"Sampling selects fewer than one nominal voxel at level {index + 1}",
                sampling_field,
            )
        levels.append(
            {
                "index": index,
                "shrink_factor": factor,
                "smoothing_sigma": float(sigma),
                "fixed_size_xyz": shrunk_size,
                "sampling_fraction": float(fraction),
                "planned_samples": math.ceil(nominal_samples),
                "initial_metric": None,
                "iterations": 0,
            }
        )
    total_samples = sum(level["planned_samples"] for level in levels)
    if (
        max(fixed.GetNumberOfPixels(), moving.GetNumberOfPixels()) > _MAX_METRIC_VOXELS
        or total_samples * int(p["iterations"]) > _MAX_SAMPLE_ITERATIONS
    ):
        raise ValidationError(
            "Registration work budget exceeded; crop or reduce sampling, levels or iterations"
        )
    return levels


class _MedicalRegistration(Block, ABC):
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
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
        Port("transform_record", "data"),
    )
    payload_reference = "moving"
    process_inputs_readonly = parallel_safe = True
    physical_optimizer_scales = False
    defaults = {
        "initialization": "geometry_centers",
        "initial_offset_xyz": [],
        "metric": "mean_squares",
        "histogram_bins": 40,
        "shrink_factors": [1],
        "smoothing_sigmas": [0.0],
        "smoothing_sigma_units": "physical",
        "sampling": "all",
        "sampling_fraction": 0.25,
        "sampling_fractions_per_level": [],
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
        "execution_mode": "in_process",
        "worker_timeout_seconds": 120.0,
        "worker_memory_mib": 2048,
        "worker_threads": 4,
    }
    parameter_choices = {
        "initialization": ("geometry_centers", "explicit_offset"),
        "metric": _METRICS,
        "smoothing_sigma_units": ("physical", "voxels"),
        "sampling": tuple(_SAMPLING),
        "interpolation": tuple(_INTERPOLATION),
        "learning_rate_estimation": tuple(_ESTIMATION),
        "input_alignment": ("same_ticket", "physical_grid"),
        "execution_mode": ("in_process", "isolated"),
    }
    parameter_ranges = {
        "histogram_bins": NumericRange(8, 256, whole=True),
        "sampling_fraction": _FRACTION_RANGE,
        "sampling_seed": NumericRange(1, 2**32 - 1, whole=True),
        "learning_rate": NumericRange(_MIN_POSITIVE),
        "min_step": NumericRange(_MIN_POSITIVE),
        "iterations": NumericRange(1, 1000, whole=True),
        "relaxation_factor": NumericRange(_MIN_POSITIVE, math.nextafter(1.0, 0.0)),
        "gradient_tolerance": NumericRange(0.0),
        "maximum_step": NumericRange(0.0),
        "outside_value": NumericRange(),
        "worker_timeout_seconds": NumericRange(0.1, 3600.0),
        "worker_memory_mib": NumericRange(256, 65536, whole=True),
        "worker_threads": NumericRange(1, 64, whole=True),
    }
    parameter_help = {
        "initialization": "Match the physical grid centers or use a specified starting offset.",
        "initial_offset_xyz": "Starting fixed-to-moving XY or XYZ offset. Empty starts at zero.",
        "metric": "Choose mean squares, correlation or Mattes mutual information.",
        "histogram_bins": "Histogram bin count for Mattes mutual information.",
        "shrink_factors": "One to sixteen integer factors in coarse-to-fine order.",
        "smoothing_sigmas": "One nonnegative Gaussian sigma per level. Zero skips smoothing.",
        "smoothing_sigma_units": "Interpret smoothing sigmas in physical units or voxels.",
        "sampling": "All voxel centers, regular sampling or seeded random sampling.",
        "sampling_fraction": "Fraction used with regular or random sampling.",
        "sampling_fractions_per_level": (
            "Optional fractions for regular or random sampling. Empty uses one fraction throughout."
        ),
        "sampling_seed": "Seed used with regular or random sampling.",
        "interpolation": "Interpolator used for metric evaluation and final intensity resampling.",
        "learning_rate": "Starting optimizer step size.",
        "min_step": "Stop when the optimizer step becomes smaller than this value.",
        "iterations": "Maximum optimizer iterations at each resolution.",
        "relaxation_factor": "Factor used to reduce the step when the search direction changes.",
        "gradient_tolerance": "Stop when the gradient magnitude is below this value.",
        "learning_rate_estimation": "When the native optimizer estimates the learning rate.",
        "maximum_step": "Maximum estimated step in physical units. Zero uses the native estimate.",
        "outside_value": "Intensity written outside the moving image after resampling.",
        "input_alignment": "Match each mask grid and, in same ticket mode, its image ticket.",
        "execution_mode": "Use the app process or a supervised worker.",
        "worker_timeout_seconds": "Wall-clock budget for an isolated fit and resampling.",
        "worker_memory_mib": "Windows job memory limit for an isolated worker in MiB.",
        "worker_threads": "Maximum SimpleITK threads in the isolated worker.",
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
        "offset_xyz": "Physical XY or XYZ offset in the homogeneous matrix's last column.",
        "info": "Transform direction, grids, metrics, valid points and native stop condition.",
        "transform_record": "Versioned fit, physical grids and intensity resampling settings.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        offset = p["initial_offset_xyz"]
        if offset != []:
            medical_coordinate_rows([offset], "initial_offset_xyz")
        factors = p["shrink_factors"]
        if (
            not isinstance(factors, list)
            or not 1 <= len(factors) <= _MAX_RESOLUTION_LEVELS
            or any(type(factor) is not int or not 1 <= factor <= 2**32 - 1 for factor in factors)
            or any(coarse < fine for coarse, fine in zip(factors, factors[1:], strict=False))
        ):
            raise ValidationError(
                "Supply one to sixteen positive integer shrink factors in coarse-to-fine order",
                "shrink_factors",
            )
        _validate_level_values(
            p["smoothing_sigmas"], len(factors), _SIGMA_RANGE, "Smoothing sigma", "smoothing_sigmas"
        )
        per_level_fractions = p["sampling_fractions_per_level"]
        if not isinstance(per_level_fractions, list) or per_level_fractions:
            _validate_level_values(
                per_level_fractions,
                len(factors),
                _FRACTION_RANGE,
                "Sampling fraction",
                "sampling_fractions_per_level",
            )
        if p["learning_rate_estimation"] == "never" and float(p["min_step"]) > float(
            p["learning_rate"]
        ):
            raise ValidationError("Minimum step must not exceed the learning rate", "min_step")

    @abstractmethod
    def _initial_transform(self, sitk, fixed, moving, inputs):
        """Initialize the native transform in physical coordinates."""

    @abstractmethod
    def _transform_fields(self, sitk, transform):
        """Return a homogeneous matrix and model-specific diagnostics."""

    def _explicit_offset(self, dimension):
        offset = self.parameters["initial_offset_xyz"] or [0.0] * dimension
        if len(offset) != dimension:
            raise ValidationError(
                "Initial offset dimension must match the images", "initial_offset_xyz"
            )
        return offset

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

    def _set_optimizer_transform(self, operator, transform):
        operator.SetInitialTransform(transform, inPlace=True)

    def _fit(self, sitk, fixed, moving, masks, transform, levels):
        p = self.parameters
        operator = sitk.ImageRegistrationMethod()
        metric = p["metric"]
        if metric == "mean_squares":
            operator.SetMetricAsMeanSquares()
        elif metric == "correlation":
            operator.SetMetricAsCorrelation()
        else:
            operator.SetMetricAsMattesMutualInformation(int(p["histogram_bins"]))
        operator.SetShrinkFactorsPerLevel(p["shrink_factors"])
        operator.SetSmoothingSigmasPerLevel(p["smoothing_sigmas"])
        operator.SetSmoothingSigmasAreSpecifiedInPhysicalUnits(
            p["smoothing_sigma_units"] == "physical"
        )
        sampling = p["sampling"]
        operator.SetMetricSamplingStrategy(getattr(operator, _SAMPLING[sampling]))
        if sampling != "all":
            seed = int(p["sampling_seed"])
            if p["sampling_fractions_per_level"]:
                fractions = [level["sampling_fraction"] for level in levels]
                operator.SetMetricSamplingPercentagePerLevel(fractions, seed)
            else:
                operator.SetMetricSamplingPercentage(float(p["sampling_fraction"]), seed)
        fixed_mask, moving_mask = masks
        if fixed_mask is not None:
            operator.SetMetricFixedMask(fixed_mask)
        if moving_mask is not None:
            operator.SetMetricMovingMask(moving_mask)
        operator.SetInterpolator(getattr(sitk, _INTERPOLATION[p["interpolation"]]))
        if self.physical_optimizer_scales or p["learning_rate_estimation"] != "never":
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
        self._set_optimizer_transform(operator, transform)
        capture_progress = captures(self, "registration_progress")
        stopped = False
        last_update = 0.0

        def stop_if_requested():
            nonlocal stopped
            if stopped or self._cancelled():
                stopped = True
                # SimpleITK stops only the current optimizer. Keep the stop latched
                # so later levels also stop at their first optimizer callback.
                operator.StopRegistration()
            return stopped

        def report_progress(phase, level):
            index = level["index"] + 1
            if phase == "level_started":
                detail = f"shrink factor {level['shrink_factor']}"
            elif phase == "level_finished":
                detail = f"finished after {level['iterations']} iterations"
            else:
                detail = f"iteration {level['iterations']} of at most {p['iterations']}"
            data = {
                "phase": phase,
                "level": index,
                "level_count": len(levels),
                "shrink_factor": level["shrink_factor"],
                "iteration": level["iterations"],
                "iteration_limit": int(p["iterations"]),
                "message": f"Registration level {index}/{len(levels)} · {detail}",
            }
            if phase != "level_started":
                metric_value = float(operator.GetMetricValue())
                data["metric_value"] = metric_value if math.isfinite(metric_value) else None
                data["metric_valid_points"] = int(operator.GetMetricNumberOfValidPoints())
            self.report_event("registration_progress", data)

        def finish_level(level):
            level.update(
                metric_value=float(operator.GetMetricValue()),
                metric_valid_points=int(operator.GetMetricNumberOfValidPoints()),
                stop_condition=operator.GetOptimizerStopConditionDescription(),
            )
            if capture_progress:
                report_progress("level_finished", level)

        def record_transition():
            if stop_if_requested():
                return
            # At a new level's event, the optimizer still holds the preceding level's result.
            index = int(operator.GetCurrentLevel())
            if index:
                finish_level(levels[index - 1])
            if capture_progress and not stop_if_requested():
                report_progress("level_started", levels[index])

        def record_iteration():
            nonlocal last_update
            if stop_if_requested():
                return
            level = levels[int(operator.GetCurrentLevel())]
            if level["iterations"] == 0:
                level["initial_metric"] = float(operator.GetMetricValue())
            level["iterations"] += 1
            if capture_progress:
                now = monotonic()
                if level["iterations"] == 1 or now - last_update >= _PROGRESS_INTERVAL_SECONDS:
                    report_progress("iteration", level)
                    last_update = now

        operator.AddCommand(sitk.sitkMultiResolutionIterationEvent, record_transition)
        operator.AddCommand(sitk.sitkIterationEvent, record_iteration)
        try:
            self._check_registration_stop("optimization")
            operator.Execute(fixed, moving)
            if stopped:
                raise _RegistrationCancelled("optimization")
            self._check_registration_stop("optimization")
            finish_level(levels[-1])
        except RuntimeError:
            if stopped:
                raise _RegistrationCancelled("optimization") from None
            raise
        finally:
            operator.RemoveAllCommands()
        for level in levels:
            if not level["metric_valid_points"] or not math.isfinite(level["metric_value"]):
                raise ValidationError(
                    f"Registration found no finite metric on overlapping points at level "
                    f"{level['index'] + 1}",
                    "fixed",
                    "moving",
                )
            first_metric = level["initial_metric"]
            if first_metric is not None and not math.isfinite(first_metric):
                raise ValidationError("Registration started a level with a nonfinite metric")
        final = levels[-1]
        return {
            "metric": metric,
            "initial_metric": levels[0]["initial_metric"],
            "metric_value": final["metric_value"],
            "metric_valid_points": final["metric_valid_points"],
            "iterations": sum(level["iterations"] for level in levels),
            "stop_condition": final["stop_condition"],
            "levels": levels,
        }

    def process(self, inputs):
        try:
            if self.parameters["execution_mode"] == "isolated":
                from .simpleitk_registration_worker import run_isolated

                self._check_registration_stop("preparation")
                fixed, moving, _ = self._registration_images(inputs)
                try:
                    return run_isolated(self, inputs, fixed, moving)
                except InterruptedError:
                    raise _RegistrationCancelled("isolated worker") from None
            return self._register(inputs)
        except _RegistrationCancelled as cancelled:
            phase = str(cancelled)
            message = f"Medical registration cancelled during {phase}"
            self.report_event("registration_cancelled", {"phase": phase, "message": message})
            return Result(
                {port.name: NO_VALUE for port in self.outputs},
                passed=False,
                message=message,
                fail_reasons=[{"code": "registration_cancelled", "message": message}],
                event_data={"status": "cancelled", "phase": phase},
            )

    def _check_registration_stop(self, phase):
        if self._cancelled():
            raise _RegistrationCancelled(phase)

    def _execute_registration_filter(self, sitk, operator, phase, message, *inputs):
        self._check_registration_stop(phase)
        stopped = False

        def stop_filter():
            nonlocal stopped
            if stopped or self._cancelled():
                stopped = True
                operator.Abort()

        self.report_event("registration_progress", {"phase": phase, "message": message})
        operator.AddCommand(sitk.sitkProgressEvent, stop_filter)
        try:
            self._check_registration_stop(phase)
            output = operator.Execute(*inputs)
        except RuntimeError:
            if stopped:
                raise _RegistrationCancelled(phase) from None
            raise
        finally:
            operator.RemoveAllCommands()
        if stopped:
            raise _RegistrationCancelled(phase)
        self._check_registration_stop(phase)
        return output

    def _resample_registered_image(self, sitk, moving, fixed, transform, outside):
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(fixed)
        resampler.SetTransform(transform)
        resampler.SetInterpolator(getattr(sitk, _INTERPOLATION[self.parameters["interpolation"]]))
        resampler.SetDefaultPixelValue(outside)
        resampler.SetOutputPixelType(moving.GetPixelID())
        return self._execute_registration_filter(
            sitk, resampler, "resampling", "Resampling the full grid", moving
        )

    def _registration_images(self, inputs):
        fixed = require_medical(inputs["fixed"])
        moving = require_medical(inputs["moving"])
        if moving.GetDimension() != fixed.GetDimension():
            raise ValidationError(
                "Fixed and moving images must have the same dimension", "fixed", "moving"
            )
        return fixed, moving, _resolution_levels(self.parameters, fixed, moving)

    def _register(self, inputs):
        self._check_registration_stop("preparation")
        sitk, p = sitk_module(), self.parameters
        fixed, moving, levels = self._registration_images(inputs)
        fixed = medical_float_input(sitk, fixed)
        moving = medical_float_input(sitk, moving)
        if fixed.GetPixelID() != moving.GetPixelID():
            fixed, moving = (sitk.Cast(im, sitk.sitkFloat64) for im in (fixed, moving))
        self._check_registration_stop("preparation")
        masks = tuple(
            self._metric_mask(sitk, im, inputs, side)
            for side, im in (("fixed", fixed), ("moving", moving))
        )
        self._check_registration_stop("preparation")
        transform = self._initial_transform(sitk, fixed, moving, inputs)
        initial, _ = self._transform_fields(sitk, transform)
        if not np.isfinite(initial).all():
            raise ValidationError("Initial transform must be finite")
        info = self._fit(sitk, fixed, moving, masks, transform, levels)
        fitted, model_fields = self._transform_fields(sitk, transform)
        if not np.isfinite(fitted).all():
            raise ValidationError("Registration returned a nonfinite transform")
        outside = float(p["outside_value"])
        if moving.GetPixelID() == sitk.sitkFloat32 and abs(outside) > np.finfo(np.float32).max:
            raise ValidationError("Outside value must fit the aligned image type", "outside_value")
        output = self._resample_registered_image(sitk, moving, fixed, transform, outside)
        pixels = sitk.GetArrayViewFromImage(output)
        if not math.isfinite(pixels.min()) or not math.isfinite(pixels.max()):
            raise ValidationError("Aligned image contains nonfinite intensities", "moving")
        info.update(
            execution_mode="in_process",
            transform_direction="fixed_to_moving",
            fixed_grid=geometry(fixed),
            moving_grid=geometry(moving),
            sampling=p["sampling"],
            sampling_fraction=levels[-1]["sampling_fraction"],
            smoothing_sigma_units=p["smoothing_sigma_units"],
            sampling_seed=int(p["sampling_seed"]),
            **model_fields,
        )
        return self._finish_registration(sitk, fixed, output, transform, initial, fitted, info)

    def _finish_registration(self, sitk, fixed, output, transform, initial, fitted, info):
        info.update(
            initial_transform=initial.tolist(),
            initial_offset_xyz=initial[:-1, -1].tolist(),
        )
        return self._aligned_result(output, fitted, fitted[:-1, -1].tolist(), info)

    def _aligned_payload(self):
        return {
            key: value
            for key, value in self.input_payloads["moving"].items()
            if key not in ("spatial", "simpleitk", "pyramid")
        }

    def _record_context(self, output, info):
        sitk = sitk_module()
        return dict(
            fixed_grid=info["fixed_grid"],
            moving_grid=info["moving_grid"],
            fit={
                "block_type": self.type_id,
                "backend": "SimpleITK",
                "backend_version": sitk.Version_VersionString(),
                "settings": parameters_snapshot(self.parameters),
                "diagnostics": {
                    key: value
                    for key, value in info.items()
                    if key not in ("fixed_grid", "moving_grid", "transform_direction")
                },
            },
            resampling={
                "interpolation": self.parameters["interpolation"],
                "output_type": "float64" if output.GetPixelID() == sitk.sitkFloat64 else "float32",
                "outside": "constant",
                "outside_value": float(self.parameters["outside_value"]),
            },
        )

    def _aligned_result(self, output, matrix, offset, info):
        payload = self._aligned_payload()
        image = MedicalImage(output, payload)
        matrix = matrix.tolist()
        record = transform_record(matrix, **self._record_context(output, info))
        self._check_registration_stop("resampling")
        return Result(
            {
                "image": image,
                "transform": matrix,
                "offset_xyz": offset,
                "info": info,
                "transform_record": record,
            },
            payloads={port.name: payload for port in self.outputs},
            message=(
                f"Estimated {self.transform_name} in {info['iterations']} iterations "
                f"with {info['metric_valid_points']} points"
            ),
        )


class MedicalTranslationRegistration(_MedicalRegistration):
    type_id, title = "sitk.register_translation", "Register medical translation"
    description = "Estimate the physical shift from a fixed medical image to a moving image."
    transform_name = "translation"

    def _initial_transform(self, sitk, fixed, moving, inputs):
        dimension = fixed.GetDimension()
        if self.parameters["initialization"] == "geometry_centers":
            offset = (_physical_center(moving) - _physical_center(fixed)).tolist()
        else:
            offset = self._explicit_offset(dimension)
        if not np.isfinite(offset).all():
            raise ValidationError("Initial offset must be finite", "initial_offset_xyz")
        return sitk.TranslationTransform(dimension, offset)

    def _transform_fields(self, sitk, transform):
        matrix = np.eye(transform.GetDimension() + 1)
        matrix[:-1, -1] = transform.GetOffset()
        return matrix, {}


class _MedicalCenteredRegistration(_MedicalRegistration):
    physical_optimizer_scales = True
    defaults = {
        **_MedicalRegistration.defaults,
        "center_xyz": [],
        "initial_rotation_degrees": [],
        "rotation_order": "xyz",
    }
    parameter_choices = {**_MedicalRegistration.parameter_choices, "rotation_order": ("xyz", "yxz")}
    parameter_help = {
        **_MedicalRegistration.parameter_help,
        "initial_offset_xyz": (
            "Starting translation at the rotation center in explicit offset mode."
        ),
        "center_xyz": "Physical XY or XYZ rotation center. Empty uses the fixed grid center.",
        "initial_rotation_degrees": (
            "One angle in 2D or the angles about X, Y and Z in 3D. Empty uses zero."
        ),
        "rotation_order": "Order of applied rotations in 3D. Has no effect in 2D.",
    }
    output_help = {
        **_MedicalRegistration.output_help,
        "info": "Rotation angles, center, translation, grids, metrics and native stop condition.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        center = p["center_xyz"]
        if center != []:
            medical_coordinate_rows([center], "center_xyz")
        angles = p["initial_rotation_degrees"]
        try:
            if (
                not isinstance(angles, list)
                or len(angles) not in (0, 1, 3)
                or any(
                    type(angle) not in (float, int) or not math.isfinite(angle) for angle in angles
                )
            ):
                raise ValueError
        except ValueError, OverflowError:
            raise ValidationError(
                "Supply one finite angle for 2D, three for 3D, or an empty list",
                "initial_rotation_degrees",
            ) from None

    def _initial_transform(self, sitk, fixed, moving, inputs):
        p = self.parameters
        dimension = fixed.GetDimension()
        fixed_center = _physical_center(fixed).tolist()
        center = p["center_xyz"] or fixed_center
        if len(center) != dimension:
            raise ValidationError("Rotation center dimension must match the images", "center_xyz")
        angles = p["initial_rotation_degrees"] or [0.0] * (1 if dimension == 2 else 3)
        if len(angles) != (1 if dimension == 2 else 3):
            raise ValidationError(
                "Rotation angle count must match the image dimension", "initial_rotation_degrees"
            )
        radians = [math.radians(angle) for angle in angles]
        if dimension == 2:
            rotation = sitk.Euler2DTransform()
            rotation.SetAngle(radians[0])
        else:
            rotation = self._euler_3d(sitk)
            rotation.SetRotation(*radians)
        transform = self._pose_transform(sitk, rotation)
        transform.SetCenter(center)
        if p["initialization"] == "geometry_centers":
            mapped_center = transform.TransformPoint(fixed_center)
            translation = (_physical_center(moving) - mapped_center).tolist()
        else:
            translation = self._explicit_offset(dimension)
        transform.SetTranslation(translation)
        return transform

    def _euler_3d(self, sitk):
        rotation = sitk.Euler3DTransform()
        rotation.SetComputeZYX(self.parameters["rotation_order"] == "xyz")
        return rotation

    def _pose_transform(self, sitk, rotation):
        return rotation

    def _transform_fields(self, sitk, transform):
        dimension = transform.GetDimension()
        matrix = np.eye(dimension + 1)
        matrix[:-1, :-1] = np.asarray(transform.GetMatrix()).reshape(dimension, dimension)
        matrix[:-1, -1] = transform.TransformPoint([0.0] * dimension)
        return matrix, {
            "center_xyz": list(transform.GetCenter()),
            "translation_xyz": list(transform.GetTranslation()),
            **self._orientation(sitk, transform),
        }

    def _orientation(self, sitk, rotation):
        if rotation.GetDimension() == 2:
            angles = (rotation.GetAngle(),)
            order = None
        else:
            angles = (rotation.GetAngleX(), rotation.GetAngleY(), rotation.GetAngleZ())
            order = "xyz" if rotation.GetComputeZYX() else "yxz"
        return {
            "rotation_degrees": [math.degrees(angle) for angle in angles],
            "rotation_order": order,
        }


class MedicalRigidRegistration(_MedicalCenteredRegistration):
    type_id, title = "sitk.register_rigid", "Register medical rigid transform"
    description = "Estimate 2D or 3D rotation and translation in physical coordinates."
    transform_name = "rigid transform"


class MedicalSimilarityRegistration(_MedicalCenteredRegistration):
    type_id, title = "sitk.register_similarity", "Register medical similarity transform"
    description = "Estimate rotation, uniform scale and translation in physical coordinates."
    transform_name = "similarity transform"
    defaults = {**_MedicalCenteredRegistration.defaults, "initial_scale": 1.0}
    parameter_ranges = {
        **_MedicalCenteredRegistration.parameter_ranges,
        "initial_scale": NumericRange(_MIN_POSITIVE),
    }
    parameter_help = {
        **_MedicalCenteredRegistration.parameter_help,
        "initial_scale": "Starting positive uniform scale from fixed space to moving space.",
    }
    output_help = {
        **_MedicalCenteredRegistration.output_help,
        "info": "Uniform scale, rotation, center, translation, grids, metrics and stop condition.",
    }

    def _pose_transform(self, sitk, rotation):
        scale = float(self.parameters["initial_scale"])
        if rotation.GetDimension() == 2:
            return sitk.Similarity2DTransform(scale, rotation.GetAngle())
        transform = sitk.Similarity3DTransform()
        transform.SetMatrix(rotation.GetMatrix())
        transform.SetScale(scale)
        return transform

    def _orientation(self, sitk, transform):
        scale = transform.GetScale()
        if not math.isfinite(scale) or scale <= 0:
            raise ValidationError("Registration must return a finite positive uniform scale")
        rotation = transform
        if transform.GetDimension() == 3:
            rotation = self._euler_3d(sitk)
            rotation.SetMatrix(sitk.VersorTransform(transform.GetVersor()).GetMatrix())
        return {**super()._orientation(sitk, rotation), "scale": scale}


class MedicalAffineRegistration(_MedicalRegistration):
    type_id, title = "sitk.register_affine", "Register medical affine transform"
    description = "Estimate physical rotation, nonuniform scaling, shear and translation."
    transform_name = "affine transform"
    physical_optimizer_scales = True
    inputs = (
        *_MedicalRegistration.inputs,
        Port("initial_transform", "data", required=False, required_when_connected=True),
    )
    defaults = {**_MedicalRegistration.defaults, "initial_transform": [], "center_xyz": []}
    input_help = {
        **_MedicalRegistration.input_help,
        "initial_transform": "Optional starting fixed-to-moving matrix from a preceding block.",
    }
    output_help = {
        **_MedicalRegistration.output_help,
        "info": "Seed matrix, center, translation, principal stretches, determinant and metrics.",
    }
    parameter_help = {
        **_MedicalRegistration.parameter_help,
        "initial_transform": (
            "Starting 3×3 or 4×4 homogeneous fixed-to-moving matrix. "
            "A connected initial transform takes priority. Empty uses the initialization mode."
        ),
        "center_xyz": "Physical XY or XYZ optimizer pivot. Empty uses the fixed grid center.",
        "input_alignment": (
            "Match mask grids. Same ticket checks each mask and the initial transform "
            "against its associated image."
        ),
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        medical_affine(p["initial_transform"], "initial_transform")
        if p["center_xyz"] != []:
            medical_coordinate_rows([p["center_xyz"]], "center_xyz")

    def _initial_transform(self, sitk, fixed, moving, inputs):
        p = self.parameters
        dimension = fixed.GetDimension()
        fixed_center = _physical_center(fixed)
        center = p["center_xyz"] or fixed_center.tolist()
        if len(center) != dimension:
            raise ValidationError("Affine center dimension must match the images", "center_xyz")
        matrix = medical_affine(
            inputs.get("initial_transform", p["initial_transform"]), "initial_transform"
        )
        if "initial_transform" in inputs:
            require_matching_medical_ticket(self, "initial_transform", "moving")
            if matrix is None:
                raise ValidationError(
                    "The connected initial transform is empty", "initial_transform"
                )
        transform = medical_affine_transform(
            sitk, matrix, dimension, "initial_transform", center=center
        )
        if matrix is None:
            if p["initialization"] == "geometry_centers":
                translation = (_physical_center(moving) - fixed_center).tolist()
            else:
                translation = self._explicit_offset(dimension)
            transform.SetTranslation(translation)
        return transform

    def _transform_fields(self, sitk, transform):
        dimension = transform.GetDimension()
        matrix = np.eye(dimension + 1)
        linear = np.asarray(transform.GetMatrix()).reshape(dimension, dimension)
        matrix[:-1, :-1] = linear
        matrix[:-1, -1] = transform.TransformPoint([0.0] * dimension)
        determinant = float(np.linalg.det(linear))
        if not math.isfinite(determinant) or determinant == 0:
            raise ValidationError("Affine transform must have a finite nonzero determinant")
        return matrix, {
            "center_xyz": list(transform.GetCenter()),
            "translation_xyz": list(transform.GetTranslation()),
            "principal_stretches": np.linalg.svd(linear, compute_uv=False).tolist(),
            "determinant": determinant,
        }
