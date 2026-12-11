"""Kernel radius validation on calibrated native medical grids."""

import numpy as np

from .parameter_validation import ValidationError

_MAX_RADIUS = 64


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
