"""Fit a medical fixed-to-moving transform from weighted physical landmarks."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .simpleitk_affine import medical_affine
from .simpleitk_alignment import require_matching_medical_ticket
from .simpleitk_coordinates import (
    medical_coordinate_rows,
    medical_coordinates_in_frame,
    medical_frame_id,
)
from .simpleitk_image import geometry, require_medical
from .simpleitk_transforms import transform_record

_MODELS = ("translation", "rigid", "similarity", "affine")
_RANK_TOLERANCE = 1e-8


def _landmark_weights(value):
    message = "Supply a list of finite nonnegative landmark weights"
    if not isinstance(value, list) or any(type(weight) not in (int, float) for weight in value):
        raise ValidationError(message, "weights")
    try:
        weights = np.asarray(value, dtype=np.float64)
    except OverflowError:
        raise ValidationError(message, "weights") from None
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValidationError(message, "weights")
    return weights


def _centered_landmarks(points, weights):
    # Measure differences from a sample first to preserve detail at large physical origins.
    local = points - points[0]
    local_center = weights @ local
    return local - local_center, points[0] + local_center


def _fit_linear(source, target, weights, model):
    dimension = source.shape[1]
    if model == "translation":
        return np.eye(dimension)
    source_span = np.abs(source).max()
    target_span = np.abs(target).max()
    if source_span == 0 or target_span == 0:
        raise ValidationError("Landmark pairs do not span the selected transform")
    root = np.sqrt(weights)[:, None]
    x = source / source_span * root
    y = target / target_span * root
    if model == "affine":
        fit, _, rank, _ = np.linalg.lstsq(x, y, rcond=_RANK_TOLERANCE)
        if rank != dimension or np.linalg.matrix_rank(fit, rtol=_RANK_TOLERANCE) != dimension:
            raise ValidationError("Affine landmarks must span the image dimension on both sides")
        return fit.T * (target_span / source_span)

    left, singular, right = np.linalg.svd(y.T @ x)
    if singular[dimension - 2] <= singular[0] * _RANK_TOLERANCE:
        raise ValidationError("Landmark pairs do not constrain the selected rotation")
    # The rotation must preserve handedness regardless of the raw SVD solution.
    signs = np.ones(dimension)
    signs[-1] = np.copysign(1.0, np.linalg.det(left @ right))
    rotation = (left * signs) @ right
    if model == "rigid":
        return rotation
    scale = (singular @ signs) / np.sum(x**2) * (target_span / source_span)
    if not np.isfinite(scale) or scale <= 0:
        raise ValidationError("Landmark similarity needs a finite positive scale")
    return scale * rotation


class MedicalLandmarkRegistration(Block):
    type_id, title = "sitk.register_landmarks", "Initialize medical registration from landmarks"
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
    description = "Fit a physical transform from ordered corresponding landmarks."
    payload_reference = "moving"
    process_inputs_readonly = parallel_safe = True
    inputs = (
        Port("fixed", "sitk"),
        Port("moving", "sitk"),
        Port("fixed_points", "data", required=False, required_when_connected=True),
        Port("moving_points", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("transform", "data"),
        Port("residuals", "data"),
        Port("info", "data"),
        Port("transform_record", "data"),
    )
    defaults = {
        "model": "rigid",
        "fixed_points_xyz": [],
        "moving_points_xyz": [],
        "fixed_frame_id": "",
        "moving_frame_id": "",
        "weights": [],
        "input_alignment": "same_ticket",
    }
    parameter_choices = {"model": _MODELS, "input_alignment": ("same_ticket", "physical_grid")}
    parameter_help = {
        "model": "Use translation, rigid, similarity or affine fitting in the image dimension.",
        "fixed_points_xyz": "Ordered fixed-image physical XY or XYZ rows when the port is unwired.",
        "moving_points_xyz": (
            "Ordered moving-image physical XY or XYZ rows when the port is unwired."
        ),
        "fixed_frame_id": "Frame name for fixed coordinate documents. Blank uses the fixed image.",
        "moving_frame_id": (
            "Frame name for moving coordinate documents. Blank uses the moving image."
        ),
        "weights": "One weight per pair. Zero excludes a pair. Empty uses equal weights.",
        "input_alignment": "Same ticket compares each point list to its corresponding image.",
    }
    input_help = {
        "fixed": "Reference image and physical frame of the fixed landmarks.",
        "moving": "Moving image and physical frame of the moving landmarks.",
        "fixed_points": "Physical rows or a SimpleITK physical-coordinate document.",
        "moving_points": "Corresponding physical rows or a SimpleITK physical-coordinate document.",
    }
    output_help = {
        "transform": "Homogeneous fixed-to-moving matrix for registration or medical resampling.",
        "residuals": "Distance error for each pair in physical units, including excluded pairs.",
        "info": "Frame names, pair counts, weighted RMS error and maximum included residual.",
        "transform_record": "Fit and physical grids for saving the landmark transform.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        for side in ("fixed", "moving"):
            field = f"{side}_points_xyz"
            medical_coordinate_rows(p[field], field)
            medical_frame_id(None, p[f"{side}_frame_id"])
        _landmark_weights(p["weights"])

    def _landmarks(self, inputs, side):
        reference = inputs[side]
        image = require_medical(reference)
        frame_id = medical_frame_id(reference, self.parameters[f"{side}_frame_id"])
        port = f"{side}_points"
        field = port if port in inputs else f"{port}_xyz"
        points = medical_coordinates_in_frame(
            inputs.get(port, self.parameters[f"{port}_xyz"]),
            field,
            "physical",
            frame_id,
            geometry(image),
        )
        if port in inputs:
            require_matching_medical_ticket(self, port, side)
        return points, frame_id

    def process(self, inputs):
        fixed, fixed_frame = self._landmarks(inputs, "fixed")
        moving, moving_frame = self._landmarks(inputs, "moving")
        if fixed.shape[1] != moving.shape[1]:
            raise ValidationError("Fixed and moving landmark images must have the same dimension")
        if len(fixed) != len(moving):
            raise ValidationError("Supply the same number of fixed and moving landmarks")
        model = self.parameters["model"]
        count, dimension = fixed.shape
        minimum = {
            "translation": 1,
            "rigid": dimension,
            "similarity": dimension,
            "affine": dimension + 1,
        }[model]
        weights = _landmark_weights(self.parameters["weights"])
        if not len(weights):
            weights = np.ones(count)
        if len(weights) != count:
            raise ValidationError("Supply one weight per landmark pair", "weights")
        scale = weights.max(initial=0.0)
        if scale:
            weights /= scale
        included = weights > 0
        used = int(included.sum())
        if used < minimum:
            raise ValidationError(f"{model.capitalize()} needs at least {minimum} included pairs")
        weights = weights[included] / weights.sum()
        with np.errstate(over="ignore", invalid="ignore"):
            source, source_center = _centered_landmarks(fixed[included], weights)
            target, target_center = _centered_landmarks(moving[included], weights)
            if not np.isfinite(source).all() or not np.isfinite(target).all():
                raise ValidationError("Landmark differences exceed the finite numeric range")
            linear = _fit_linear(source, target, weights, model)
            matrix = np.eye(dimension + 1)
            matrix[:-1, :-1] = linear
            matrix[:-1, -1] = target_center - linear @ source_center
            medical_affine(matrix, "transform")
            residuals = np.hypot.reduce(
                (fixed - source_center) @ linear.T - (moving - target_center), axis=1
            )
        if not np.isfinite(residuals).all():
            raise ValidationError("Landmark residuals exceed the finite numeric range")
        maximum = float(residuals[included].max())
        rms = 0.0
        if maximum:
            relative = residuals[included] / maximum
            rms = maximum * float(np.sqrt(weights @ relative**2))
        info = {
            "model": model,
            "transform_direction": "fixed_to_moving",
            "fixed_frame_id": fixed_frame,
            "moving_frame_id": moving_frame,
            "pair_count": count,
            "included_count": used,
            "rms_error": rms,
            "max_error": maximum,
        }
        payload = {
            key: value
            for key, value in self.input_payloads["moving"].items()
            if key not in ("spatial", "simpleitk", "pyramid")
        }
        matrix = matrix.tolist()
        record = transform_record(
            matrix,
            geometry(require_medical(inputs["fixed"])),
            geometry(require_medical(inputs["moving"])),
            fit={
                "block_type": self.type_id,
                "backend": "NumPy",
                "backend_version": np.__version__,
                "settings": {"model": model},
                "diagnostics": info,
            },
            resampling=None,
        )
        return Result(
            {
                "transform": matrix,
                "residuals": residuals.tolist(),
                "info": info,
                "transform_record": record,
            },
            payloads={port.name: payload for port in self.outputs},
            message=f"Fit {model} from {used} pairs with RMS error {rms:.4g}",
        )
