"""Coordinate validation shared by medical images and typed seed inputs."""

import numpy as np

from .parameter_validation import ValidationError

MEDICAL_COORDINATE_MODEL = "simpleitk_coordinates_v1"
_MAX_COORDINATES = 4096


def medical_frame_id(reference, name):
    if not isinstance(name, str) or len(name) > 128 or "\0" in name:
        raise ValidationError("Physical frame name must be text up to 128 characters", "frame_id")
    return name.strip() or (f"medical:{reference.identity}" if reference is not None else "")


def medical_coordinate_rows(value, field):
    if not isinstance(value, list) or len(value) > _MAX_COORDINATES:
        raise ValidationError(f"Supply up to {_MAX_COORDINATES} coordinate rows", field)
    if not value:
        return np.empty((0, 0))
    try:
        if any(
            not isinstance(row, list)
            or len(row) not in (2, 3)
            or any(type(sample) not in (int, float) for sample in row)
            for row in value
        ):
            raise ValueError
        points = np.asarray(value, dtype=np.float64)
        if not np.isfinite(points).all():
            raise ValueError
    except ValueError, OverflowError:
        raise ValidationError(
            "Supply finite XY or XYZ coordinate rows of the same length", field
        ) from None
    return points


def medical_coordinates_in_frame(supplied, field, space, frame_id, grid):
    if isinstance(supplied, dict):
        if supplied.get("model") != MEDICAL_COORDINATE_MODEL or supplied.get("space") != space:
            raise ValidationError(f"Expected a SimpleITK {space} coordinate document", field)
        if supplied.get("frame_id") != frame_id:
            raise ValidationError("Coordinates and image use different physical frames", field)
        if space == "index" and supplied.get("grid") != grid:
            raise ValidationError("Index coordinates use a different image grid", field)
        supplied = supplied.get("points_xyz")
    points = medical_coordinate_rows(supplied, field)
    dimension = grid["dimension"]
    if len(points) and points.shape[1] != dimension:
        raise ValidationError("Coordinate dimension must match the reference image", field)
    return points.reshape(-1, dimension)


def nearest_medical_voxels(indices):
    lower = np.floor(indices)
    return lower + (indices - lower >= 0.5)


def medical_seed_indices(reference, inputs, parameters):
    from .simpleitk_image import geometry, require_medical

    field = "seeds" if "seeds" in inputs else "seeds_xyz"
    supplied = inputs.get("seeds", parameters["seeds_xyz"])
    space = supplied.get("space") if isinstance(supplied, dict) else parameters["seed_space"]
    if space not in ("index", "physical"):
        raise ValidationError("Seeds must declare physical or index space", field)
    native = require_medical(reference)
    frame_id = medical_frame_id(reference, parameters["frame_id"])
    points = medical_coordinates_in_frame(supplied, field, space, frame_id, geometry(native))
    if not len(points):
        raise ValidationError("Supply at least one seed point", field)
    indices = points
    if space == "physical":
        indices = np.array(
            [native.TransformPhysicalPointToContinuousIndex(row.tolist()) for row in points]
        )
    if not np.isfinite(indices).all():
        raise ValidationError("Seed coordinates exceed the finite index range", field)
    rounded = nearest_medical_voxels(indices)
    if not np.all((rounded >= 0) & (rounded < np.array(native.GetSize()))):
        raise ValidationError("Seed is outside the medical image", field)
    return list(dict.fromkeys(tuple(row) for row in rounded.astype(int).tolist()))
