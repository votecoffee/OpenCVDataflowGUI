"""Native displacement vectors on calibrated fixed medical grids."""

import math

from .parameter_validation import ValidationError
from .simpleitk_image import geometry, same_geometry

DISPLACEMENT_MODEL = "simpleitk_displacement_v1"


def displacement_vectors(sitk, field):
    if field.GetPixelID() not in (sitk.sitkVectorFloat32, sitk.sitkVectorFloat64) or (
        field.GetNumberOfComponentsPerPixel() != field.GetDimension()
    ):
        raise ValidationError(
            "Use a floating displacement vector with one component per image dimension",
            "displacement",
        )
    vectors = sitk.GetArrayViewFromImage(field)
    if not math.isfinite(vectors.min()) or not math.isfinite(vectors.max()):
        raise ValidationError("Displacement field includes nonfinite vectors", "displacement")
    return vectors


def displacement_transform(sitk, field, reference, moving, descriptor=None):
    if not same_geometry(field, reference, tolerance=0):
        raise ValidationError(
            "Displacement field must match the exact reference grid", "displacement"
        )
    if descriptor is not None and (
        not isinstance(descriptor, dict)
        or descriptor.get("model") != DISPLACEMENT_MODEL
        or descriptor.get("direction") != "fixed_to_moving"
    ):
        raise ValidationError(
            "Displacement field must map fixed points to moving points", "displacement"
        )
    if descriptor is not None and descriptor.get("moving_grid") != geometry(moving):
        raise ValidationError(
            "Displacement field is bound to a different moving grid", "displacement"
        )
    displacement_vectors(sitk, field)
    # The native transform takes ownership of the field. Give it a separate image.
    return sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
