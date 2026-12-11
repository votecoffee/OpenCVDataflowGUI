"""Shared homogeneous medical affine validation and SimpleITK conversion."""

import numpy as np

from .parameter_validation import ValidationError


def medical_affine(value, field):
    if isinstance(value, list) and not value:
        return None
    message = "Use an invertible finite 3×3 or 4×4 homogeneous output-to-input matrix"
    try:
        matrix = np.asarray(value)
        if matrix.shape not in ((3, 3), (4, 4)) or matrix.dtype.kind not in "iuf":
            raise ValueError
        matrix = matrix.astype(np.float64)
        bottom = np.eye(matrix.shape[0])[-1]
        if not np.isfinite(matrix).all() or not np.array_equal(matrix[-1], bottom):
            raise ValueError
        _, log_det = np.linalg.slogdet(matrix[:-1, :-1])
        if not np.isfinite(log_det):
            raise ValueError
    except TypeError, ValueError, OverflowError, np.linalg.LinAlgError:
        raise ValidationError(message, field) from None
    return matrix


def medical_affine_transform(sitk, matrix, dimension, field, *, center=None):
    if matrix is None:
        transform = sitk.AffineTransform(dimension)
        if center is not None:
            transform.SetCenter(center)
        return transform
    if matrix.shape != (dimension + 1, dimension + 1):
        raise ValidationError("Affine matrix dimension must match both images", field)
    linear = matrix[:-1, :-1]
    translation = matrix[:-1, -1]
    if center is None:
        center = [0.0] * dimension
    else:
        # SimpleITK uses y = A(x - c) + c + t, while the matrix maps y = Ax + b.
        translation = translation + (linear - np.eye(dimension)) @ center
    return sitk.AffineTransform(linear.ravel().tolist(), translation.tolist(), center)
