"""Physical Jacobian and quality gates for medical displacement fields."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_deformable import MAX_DEFORMABLE_VOXELS
from .simpleitk_displacement import displacement_vectors
from .simpleitk_image import MedicalImage, check_allocation, geometry, require_medical, sitk_module


def displacement_jacobian(sitk, field):
    dimension = field.GetDimension()
    size = field.GetSize()
    if min(size) < 2:
        raise ValidationError(
            "Jacobian needs at least two voxels on each field axis", "displacement"
        )
    if field.GetNumberOfPixels() > MAX_DEFORMABLE_VOXELS:
        raise ValidationError("Jacobian supports displacement grids up to two million voxels")
    check_allocation([length + 2 for length in size], dimension, 8)
    vectors = displacement_vectors(sitk, field).astype(np.float64, copy=False)
    direction = np.asarray(field.GetDirection()).reshape(dimension, dimension)

    # The native filter differentiates along the image axes. Express both points
    # and displacement components in that basis before taking the determinant.
    with np.errstate(over="ignore", invalid="ignore"):
        if not np.array_equal(direction, np.eye(dimension)):
            vectors = vectors @ np.linalg.inv(direction).T
        padded = np.pad(vectors, [(1, 1)] * dimension + [(0, 0)], mode="edge")
        for axis in range(dimension):
            edges = np.moveaxis(padded, axis, 0)
            # Linear ghost cells give one-sided derivatives at the original boundary.
            edges[0] = edges[1] + (edges[1] - edges[2])
            edges[-1] = edges[-2] + (edges[-2] - edges[-3])
    if not math.isfinite(padded.min()) or not math.isfinite(padded.max()):
        raise ValidationError("Displacement differences exceed the finite numeric range")
    axis_field = sitk.GetImageFromArray(padded, isVector=True)
    axis_field.SetSpacing(field.GetSpacing())
    operator = sitk.DisplacementFieldJacobianDeterminantFilter()
    operator.SetUseImageSpacing(True)
    result = sitk.RegionOfInterest(operator.Execute(axis_field), size, [1] * dimension)
    result.CopyInformation(field)
    determinants = sitk.GetArrayViewFromImage(result)
    if not math.isfinite(determinants.min()) or not math.isfinite(determinants.max()):
        raise ValidationError("Displacement produced nonfinite Jacobian determinants")
    return result


class MedicalDisplacementQuality(Block):
    type_id, title = "sitk.displacement_quality", "Measure displacement Jacobian and quality"
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
    description = "Measure local volume change and flag folds or excessive deformation."
    payload_reference = "displacement"
    process_inputs_readonly = parallel_safe = True
    inputs = (
        Port("displacement", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("jacobian", "sitk"),
        Port("fold_mask", "sitk"),
        Port("range_mask", "sitk"),
        Port("info", "data"),
    )
    defaults = {
        "minimum_determinant": 0.0,
        "maximum_determinant": 0.0,
        "maximum_fold_fraction": 0.0,
        "maximum_out_of_range_fraction": 0.0,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {"input_alignment": ("same_ticket", "physical_grid")}
    parameter_ranges = {
        "minimum_determinant": NumericRange(0.0),
        "maximum_determinant": NumericRange(0.0),
        "maximum_fold_fraction": NumericRange(0.0, 1.0),
        "maximum_out_of_range_fraction": NumericRange(0.0, 1.0),
    }
    parameter_help = {
        "minimum_determinant": "Lower limit for positive determinants. Zero disables the limit.",
        "maximum_determinant": "Upper limit for positive determinants. Zero disables the limit.",
        "maximum_fold_fraction": (
            "Largest allowed fraction of included voxels with determinant ≤ 0."
        ),
        "maximum_out_of_range_fraction": "Largest allowed fraction outside the positive limits.",
        "input_alignment": (
            "Require the mask grid to match, and compare known tickets in same ticket mode."
        ),
    }
    input_help = {
        "displacement": "Physical displacement components on a calibrated 2D or 3D image grid.",
        "mask": "Optional integer inclusion mask for counts and judgments.",
    }
    output_help = {
        "jacobian": "Determinant of the physical mapping at every field voxel.",
        "fold_mask": "Included voxels with nonpositive determinant, marked as label 1.",
        "range_mask": "Included positive determinants outside the configured limits.",
        "info": "Selected voxel counts, fractions and determinant statistics.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        minimum, maximum = float(p["minimum_determinant"]), float(p["maximum_determinant"])
        if maximum and maximum < minimum:
            raise ValidationError(
                "Maximum determinant must be at least the minimum", "maximum_determinant"
            )

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        field = require_medical(inputs["displacement"])
        included = None
        if "mask" in inputs:
            mask = aligned_medical_input(self, field, inputs, "mask")
            require_integer_labels(mask, "mask")
            included = sitk.GetArrayViewFromImage(mask) != 0
            if not included.any():
                raise ValidationError("Jacobian mask must select at least one voxel", "mask")
        jacobian = displacement_jacobian(sitk, field)
        determinants = sitk.GetArrayViewFromImage(jacobian)
        values = determinants.ravel() if included is None else determinants[included]
        count = int(values.size)
        folds = determinants <= 0
        lower, upper = float(p["minimum_determinant"]), float(p["maximum_determinant"])
        outside = (determinants > 0) & (
            (determinants < lower) | ((determinants > upper) if upper else False)
        )
        if included is not None:
            folds &= included
            outside &= included
        fold_count = int(np.count_nonzero(folds))
        outside_count = int(np.count_nonzero(outside))
        fold_fraction, outside_fraction = fold_count / count, outside_count / count
        scale = max(abs(float(values.min())), abs(float(values.max()))) or 1.0
        scaled = values / scale
        p05, median, p95 = (np.percentile(scaled, [5, 50, 95]) * scale).tolist()
        info = {
            "grid": geometry(field),
            "selected_voxels": count,
            "fold_voxels": fold_count,
            "fold_fraction": fold_fraction,
            "out_of_range_voxels": outside_count,
            "out_of_range_fraction": outside_fraction,
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(scaled.mean()) * scale,
            "standard_deviation": float(scaled.std()) * scale,
            "p05": p05,
            "median": median,
            "p95": p95,
            "limits": {
                "minimum_determinant": lower if lower else None,
                "maximum_determinant": upper if upper else None,
                "maximum_fold_fraction": float(p["maximum_fold_fraction"]),
                "maximum_out_of_range_fraction": float(p["maximum_out_of_range_fraction"]),
            },
        }
        reasons = []
        if fold_fraction > float(p["maximum_fold_fraction"]):
            reasons.append(
                {"code": "nonpositive_jacobian", "message": "Fold fraction exceeds limit"}
            )
        if outside_fraction > float(p["maximum_out_of_range_fraction"]):
            reasons.append(
                {"code": "jacobian_range", "message": "Out-of-range fraction exceeds limit"}
            )
        payload = {
            key: value
            for key, value in self.input_payloads["displacement"].items()
            if key not in ("spatial", "simpleitk", "pyramid", "medical_displacement")
        }
        masks = {}
        for name, pixels in (("fold_mask", folds), ("range_mask", outside)):
            mask = sitk.GetImageFromArray(pixels.astype(np.uint8))
            mask.CopyInformation(field)
            masks[name] = MedicalImage(mask, payload)
        return Result(
            {"jacobian": MedicalImage(jacobian, payload), **masks, "info": info},
            payloads={port.name: payload for port in self.outputs},
            passed=not reasons,
            fail_reasons=reasons,
            message=f"{fold_count} folded and {outside_count} out-of-range voxels of {count}",
        )
