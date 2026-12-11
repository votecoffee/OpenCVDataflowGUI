"""Bounded multiscale Demons registration and physical displacement replay."""

import copy
import math

import numpy as np

from .core import Block, Port, Result
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .simpleitk_image import (
    MedicalImage,
    geometry,
    pixel_types,
    require_medical,
    same_geometry,
    sitk_module,
    to_opencv,
)

METHODS = {
    "classic": "DemonsRegistrationFilter",
    "fast_symmetric": "FastSymmetricForcesDemonsRegistrationFilter",
    "symmetric": "SymmetricForcesDemonsRegistrationFilter",
    "diffeomorphic": "DiffeomorphicDemonsRegistrationFilter",
}
GRADIENTS = {
    "symmetric": "Symmetric", "fixed": "Fixed",
    "warped_moving": "WarpedMoving", "mapped_moving": "MappedMoving",
}
DISPLACEMENT_MODEL = "simpleitk_displacement_v1"
MAX_VOXELS = 2_000_000
MAX_VOXEL_ITERATIONS = 80_000_000


def _scalar(value, field):
    image = require_medical(value)
    if (
        image.GetNumberOfPixels() > MAX_VOXELS
        or min(image.GetSize()) < 2
        or image.GetPixelIDTypeAsString().startswith("vector")
    ):
        raise ValidationError(
            "Use a scalar image with 2 or more voxels per axis and up to 2 million voxels", field
        )
    data = sitk_module().GetArrayViewFromImage(image)
    limit = np.finfo(np.float32).max
    if not -limit <= data.min() <= data.max() <= limit:
        raise ValidationError("Intensity samples must be finite within the Float32 range", field)
    return image


def _displacement(sitk, value, moving, descriptor, field):
    native = require_medical(value)
    if (
        native.GetNumberOfPixels() > MAX_VOXELS
        or native.GetDimension() != moving.GetDimension()
        or native.GetNumberOfComponentsPerPixel() != native.GetDimension()
        or native.GetPixelID() not in (sitk.sitkVectorFloat32, sitk.sitkVectorFloat64)
        or not np.isfinite(sitk.GetArrayViewFromImage(native)).all()
    ):
        raise ValidationError("Use finite physical vectors with one component per dimension", field)
    if descriptor is not None and (
        not isinstance(descriptor, dict)
        or descriptor.get("model") != DISPLACEMENT_MODEL
        or descriptor.get("direction") != "fixed_to_moving"
        or descriptor.get("moving_grid") != geometry(moving)
    ):
        raise ValidationError("Displacement must map to the supplied moving image grid", field)
    return sitk.Cast(native, sitk.sitkVectorFloat64)


def _schedule(p):
    factors, sigmas = p["shrink_factors"], p["smoothing_sigmas"]
    if (
        not isinstance(factors, list) or not 1 <= len(factors) <= 4
        or any(type(f) is not int or not 1 <= f <= 16 for f in factors)
        or factors[-1] != 1 or any(a <= b for a, b in zip(factors, factors[1:]))
    ):
        raise ValidationError("Use 1–4 decreasing shrink factors ending at 1", "shrink_factors")
    if not isinstance(sigmas, list) or len(sigmas) != len(factors):
        raise ValidationError("Supply one physical smoothing sigma per level", "smoothing_sigmas")
    for sigma in sigmas:
        NumericRange(0, 100).check(sigma, "Smoothing sigma", "smoothing_sigmas")
    return list(zip(factors, map(float, sigmas)))


def _level(sitk, image, factor, sigma):
    filtered = sitk.SmoothingRecursiveGaussian(image, sigma) if sigma else image
    if factor == 1:
        return filtered
    shape = image.GetSize()
    size = [(n - 1) // factor + 1 for n in shape]
    spacing = [dx * (n - 1) / (k - 1) for dx, n, k in zip(image.GetSpacing(), shape, size)]
    return sitk.Resample(
        filtered, size, sitk.Transform(image.GetDimension(), sitk.sitkIdentity),
        sitk.sitkLinear, image.GetOrigin(), spacing, image.GetDirection(),
    )


def _filter(sitk, p):
    operator = getattr(sitk, METHODS[p["method"]])()
    operator.SetNumberOfIterations(int(p["iterations"]))
    operator.SetNumberOfWorkUnits(int(p["work_units"]))
    operator.SetMaximumRMSError(float(p["maximum_rms_error"]))
    operator.SetIntensityDifferenceThreshold(float(p["intensity_difference_threshold"]))
    operator.SetUseImageSpacing(p["use_image_spacing"])
    operator.SetSmoothDisplacementField(p["smooth_displacement"])
    operator.SetStandardDeviations(float(p["displacement_sigma"]))
    operator.SetSmoothUpdateField(p["smooth_update"])
    operator.SetUpdateFieldStandardDeviations(float(p["update_sigma"]))
    if p["method"] in ("fast_symmetric", "diffeomorphic"):
        operator.SetMaximumUpdateStepLength(float(p["maximum_step"]))
        operator.SetUseGradientType(getattr(operator, GRADIENTS[p["gradient"]]))
    if p["method"] == "diffeomorphic":
        operator.SetUseFirstOrderExp(p["first_order_exponential"])
    if p["method"] == "classic":
        operator.SetUseMovingImageGradient(p["classic_moving_gradient"])
    return operator


def _resample(sitk, image, field, mode, outside, output_type):
    transform = sitk.DisplacementFieldTransform(sitk.Image(field))
    interpolator = sitk.sitkNearestNeighbor if mode == "nearest" else sitk.sitkLinear
    return sitk.Resample(image, field, transform, interpolator, outside, output_type)


def _review(fixed, aligned, index):
    a, _, payload = to_opencv(fixed, index=index)
    b, _, _ = to_opencv(aligned, index=index)
    payload.pop("simpleitk", None)
    lo, hi = np.percentile(a, (1, 99))
    if hi <= lo:
        lo, hi = float(np.min(a)), float(np.max(a))
    scale = float(hi - lo) or 1.0
    aa, bb = (np.rint(255 * np.clip((np.asarray(x, np.float64) - lo) / scale, 0, 1))
              .astype(np.uint8) for x in (a, b))
    return ImageArray(np.stack((aa, bb, aa), axis=-1), "rgb"), payload


class MedicalDemonsRegistration(Block):
    type_id, title = "sitk.register_demons", "Register medical images with Demons"
    category, block_type, subtype = "SimpleITK", "Image processing", "Registration"
    description = "Fit a physical displacement field on a calibrated fixed image grid."
    payload_reference = "fixed"
    process_inputs_readonly = True
    preview_safe = False
    inputs = (
        Port("fixed", "sitk"), Port("moving", "sitk"),
        Port("initial_displacement", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image", "sitk"), Port("displacement", "sitk"), Port("info", "data"),
        Port("review", required=False),
    )
    defaults = {
        "method": "fast_symmetric", "iterations": 40, "work_units": 4,
        "shrink_factors": [2, 1], "smoothing_sigmas": [1.0, 0.0],
        "smooth_displacement": True, "displacement_sigma": 1.0,
        "smooth_update": False, "update_sigma": 1.0, "maximum_rms_error": 0.02,
        "intensity_difference_threshold": 0.001, "maximum_step": 0.5, "gradient": "symmetric",
        "use_image_spacing": True, "first_order_exponential": False,
        "classic_moving_gradient": False, "review_slice": -1,
    }
    parameter_choices = {"method": tuple(METHODS), "gradient": tuple(GRADIENTS)}
    parameter_ranges = {
        "iterations": NumericRange(1, 500, whole=True),
        "work_units": NumericRange(1, 8, whole=True),
        "displacement_sigma": NumericRange(0, 20),
        "update_sigma": NumericRange(0, 20),
        "maximum_rms_error": NumericRange(0),
        "intensity_difference_threshold": NumericRange(0),
        "maximum_step": NumericRange(0, 20),
        "review_slice": NumericRange(-1, 65535, whole=True),
    }
    parameter_help = {
        "method": "Select a native SimpleITK Demons filter.",
        "iterations": "Maximum iterations per pyramid level.",
        "work_units": "Native work units per executed filter.",
        "shrink_factors": "Decreasing whole-image scale factors. End at 1 for the full grid.",
        "smoothing_sigmas": "Gaussian sigma per scale in physical units. Zero skips smoothing.",
        "smooth_displacement": "Apply Gaussian regularization to the accumulated field.",
        "displacement_sigma": "Accumulated field smoothing sigma in voxels at the current level.",
        "smooth_update": "Apply Gaussian regularization to each incremental update.",
        "update_sigma": "Update field smoothing sigma in voxels at the current level.",
        "maximum_rms_error": "Stop a level when the native RMS change reaches this limit.",
        "intensity_difference_threshold": "Ignore smaller absolute intensity differences.",
        "maximum_step": "Update step limit for fast symmetric and diffeomorphic methods.",
        "gradient": "Gradient source used by the fast symmetric and diffeomorphic methods.",
        "use_image_spacing": "Use native physical spacing in gradient and update calculations.",
        "first_order_exponential": "Use first-order exponentiation with diffeomorphic Demons.",
        "classic_moving_gradient": "Use the moving gradient with the classic Demons method.",
        "review_slice": "Fixed Z slice for magenta/green alignment review. -1 selects middle.",
    }
    input_help = {
        "fixed": "Scalar fixed image. Owns the output grid and ticket.",
        "moving": "Same-grid scalar moving image with corresponding intensity values.",
        "initial_displacement": "Optional fixed-grid physical vectors into the moving image.",
    }
    output_help = {
        "image": "Float32 moving intensities resampled onto the fixed grid.",
        "displacement": "Physical fixed-to-moving vectors, bound to the moving grid.",
        "info": "Per-level native metrics, iteration counts and displacement magnitudes.",
        "review": "Fixed intensities in magenta and aligned moving intensities in green.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _schedule(p)
        for flag in ("smooth_displacement", "smooth_update", "use_image_spacing",
                     "first_order_exponential", "classic_moving_gradient"):
            if type(p[flag]) is not bool:
                raise ValidationError("Use true or false", flag)

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        fixed, moving = (_scalar(inputs[k], k) for k in ("fixed", "moving"))
        if not same_geometry(fixed, moving, tolerance=0):
            raise ValidationError("Prealign fixed and moving images to the same physical grid")
        schedule = _schedule(p)
        size = fixed.GetSize()
        smallest = schedule[0][0]
        if any((n - 1) // smallest + 1 < 2 for n in size):
            raise ValidationError("The coarsest scale needs at least two voxels per axis")
        if any(sigma for _, sigma in schedule) and min(size) < 4:
            raise ValidationError("Gaussian smoothing needs at least four source voxels per axis")
        planned = sum(math.prod((n - 1) // factor + 1 for n in size) for factor, _ in schedule)
        if planned * int(p["iterations"]) > MAX_VOXEL_ITERATIONS:
            raise ValidationError("Demons work budget exceeded. Crop or reduce iterations.")

        field = None
        if "initial_displacement" in inputs:
            descriptor = self.input_payloads["initial_displacement"].get("medical_displacement")
            field = _displacement(
                sitk, inputs["initial_displacement"], moving, descriptor, "initial_displacement"
            )
            if not same_geometry(field, fixed, tolerance=0):
                raise ValidationError("Initial displacement must share the exact fixed grid")
        a, b = (sitk.Cast(image, sitk.sitkFloat32) for image in (fixed, moving))
        levels = []
        for factor, sigma in schedule:
            if self._cancelled():
                raise InterruptedError("Demons registration stopped")
            fixed_level = _level(sitk, a, factor, sigma)
            moving_level = _level(sitk, b, factor, sigma)
            operator = _filter(sitk, p)
            operator.AddCommand(sitk.sitkIterationEvent,
                                lambda: operator.Abort() if self._cancelled() else None)
            try:
                if field is None:
                    field = operator.Execute(fixed_level, moving_level)
                else:
                    initial = sitk.Resample(field, fixed_level)
                    field = operator.Execute(fixed_level, moving_level, initial)
            finally:
                operator.RemoveAllCommands()
            if self._cancelled():
                raise InterruptedError("Demons registration stopped")
            metric, rms = float(operator.GetMetric()), float(operator.GetRMSChange())
            if not math.isfinite(metric) or not math.isfinite(rms):
                raise ValidationError("Demons produced a nonfinite metric or RMS change")
            levels.append({
                "shrink": factor, "sigma": sigma, "iterations": operator.GetElapsedIterations(),
                "metric": metric, "rms_change": rms,
            })

        vectors = sitk.GetArrayViewFromImage(field)
        magnitudes = np.hypot.reduce(vectors, axis=-1)
        if not np.isfinite(magnitudes).all():
            raise ValidationError("Demons produced nonfinite displacement magnitudes")
        largest = float(magnitudes.max())
        mean = largest * float((magnitudes / largest).mean()) if largest else 0.0
        payload = copy.deepcopy(self.input_payloads["fixed"])
        field_payload = {
            **payload, "medical_displacement": {
                "model": DISPLACEMENT_MODEL, "direction": "fixed_to_moving",
                "moving_grid": geometry(moving),
            },
        }
        aligned = MedicalImage(_resample(sitk, b, field, "linear", 0.0, sitk.sitkFloat32), payload)
        outputs = {
            "image": aligned, "displacement": MedicalImage(field, field_payload),
            "info": {
                "method": p["method"], "levels": levels, "fixed_grid": geometry(fixed),
                "moving_grid": geometry(moving), "mean_displacement": mean,
                "max_displacement": largest,
            },
            "review": NO_VALUE,
        }
        payloads = {"image": payload, "displacement": field_payload}
        if "review" in self.exposed_outputs:
            index = int(p["review_slice"])
            if index == -1:
                index = size[2] // 2 if len(size) == 3 else 0
            outputs["review"], payloads["review"] = _review(inputs["fixed"], aligned, index)
        return Result(outputs, payloads=payloads, message=f"Demons fit across {len(levels)} scales")


class ApplyMedicalDisplacement(Block):
    type_id, title = "sitk.apply_displacement", "Resample with a medical displacement field"
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
    description = "Reuse a fixed-to-moving field to align a scalar image or transfer labels."
    payload_reference = "displacement"
    process_inputs_readonly = parallel_safe = True
    inputs = (Port("image", "sitk"), Port("displacement", "sitk"))
    outputs = (Port("image", "sitk"), Port("info", "data"))
    defaults = {"interpolation": "nearest", "outside_value": 0.0, "output_depth": "source"}
    parameter_choices = {
        "interpolation": ("nearest", "linear"), "output_depth": ("source", "float32"),
    }
    parameter_ranges = {"outside_value": NumericRange()}
    parameter_help = {
        "interpolation": "Nearest neighbor preserves label IDs; linear suits scalar intensities.",
        "outside_value": "Value where a mapped point falls outside the moving image.",
        "output_depth": "Use source pixel depth or Float32 for interpolated intensities.",
    }
    input_help = {
        "image": "Moving scalar image or label map on the declared moving grid.",
        "displacement": "Physical fixed-to-moving vectors sampled on the desired output grid.",
    }

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        image = _scalar(inputs["image"], "image")
        payload = copy.deepcopy(self.input_payloads["displacement"])
        descriptor = payload.pop("medical_displacement", None)
        field = _displacement(sitk, inputs["displacement"], image, descriptor, "displacement")
        pixel_type = image.GetPixelID() if p["output_depth"] == "source" else sitk.sitkFloat32
        dtype = pixel_types()[pixel_type]
        limits = np.iinfo(dtype) if dtype.kind in "iu" else np.finfo(dtype)
        outside = float(p["outside_value"])
        if not limits.min <= outside <= limits.max:
            raise ValidationError("Outside value exceeds the output depth range", "outside_value")
        output = _resample(sitk, image, field, p["interpolation"], outside, pixel_type)
        aligned = MedicalImage(output, payload)
        return Result(
            {"image": aligned, "info": aligned.describe()}, payloads={"image": payload},
            message="Resampled on the displacement field grid",
        )
