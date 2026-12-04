"""Shared volume footprints with explicit XYZ anchors and ZYX arrays."""

import numpy as np

from .parameter_validation import NumericRange, ValidationError

_RADIUS = NumericRange(0, 15, whole=True)
_SHIFT = NumericRange(-15, 15, whole=True)
_MAX_AXIS = 31

FOOTPRINT_DEFAULTS = {
    "footprint": "ellipsoid",
    "radius": 1,
    "radius_xyz": [],
    "custom_footprint": [],
    "shift_xyz": [0, 0, 0],
}
FOOTPRINT_CHOICES = {"footprint": ("ellipsoid", "box", "octahedron", "cross", "custom")}
FOOTPRINT_RANGES = {"radius": _RADIUS}
FOOTPRINT_HELP = {
    "radius": "Common footprint radius in voxels for a preset shape.",
    "radius_xyz": "Optional integer radii in X, Y, Z voxel order for a preset.",
    "custom_footprint": "Nested 0/1 array in Z, Y, X order, up to 31 cells per axis.",
    "shift_xyz": "Offset from the floor-centered footprint anchor in X, Y, Z order.",
}


def _xyz(values, field, limits):
    if not isinstance(values, list) or len(values) != 3:
        raise ValidationError("Use a list of three values in X, Y, Z order", field)
    return tuple(limits.check(value, field.replace("_", " "), field) for value in values)


def _footprint(p):
    shape = p["footprint"]
    if shape == "custom":
        try:
            footprint = np.asarray(p["custom_footprint"])
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "Enter a rectangular Z, Y, X binary array", "custom_footprint"
            ) from exc
        if (
            footprint.ndim != 3
            or not all(1 <= size <= _MAX_AXIS for size in footprint.shape)
            or footprint.dtype.kind not in "biuf"
            or not np.isin(footprint, (0, 1)).all()
            or not footprint.any()
        ):
            raise ValidationError(
                "Enter an active 0/1 Z, Y, X footprint with up to 31 cells per axis",
                "custom_footprint",
            )
        return footprint.astype(np.uint8)
    radii = p["radius_xyz"]
    if isinstance(radii, list) and not radii:
        radius = _RADIUS.check(p["radius"], "Radius", "radius")
        radii = (radius,) * 3
    else:
        radii = _xyz(radii, "radius_xyz", _RADIUS)
    rx, ry, rz = radii
    if shape == "box":
        return np.ones((2 * rz + 1, 2 * ry + 1, 2 * rx + 1), dtype=np.uint8)
    z, y, x = np.ogrid[-rz : rz + 1, -ry : ry + 1, -rx : rx + 1]
    if shape == "cross":
        active = ((z == 0) & (y == 0)) | ((z == 0) & (x == 0)) | ((y == 0) & (x == 0))
    else:
        distances = (z / max(rz, 1), y / max(ry, 1), x / max(rx, 1))
        if shape == "octahedron":
            active = sum(np.abs(axis) for axis in distances) <= 1.0 + 1e-12
        else:
            active = sum(axis**2 for axis in distances) <= 1.0 + 1e-12
    return active.astype(np.uint8)


def centered_volume_footprint(p):
    """Return an odd centered ZYX stencil and its unpadded XYZ geometry."""
    footprint = _footprint(p)
    shift = _xyz(p["shift_xyz"], "shift_xyz", _SHIFT)
    anchors = tuple(
        size // 2 + delta for size, delta in zip(footprint.shape, shift[::-1], strict=True)
    )
    if any(not 0 <= anchor < size for size, anchor in zip(footprint.shape, anchors, strict=True)):
        raise ValidationError("Shift must keep the anchor inside the footprint", "shift_xyz")
    padding = []
    for size, anchor in zip(footprint.shape, anchors, strict=True):
        end = size - 1 - anchor
        radius = max(anchor, end)
        padding.append((radius - anchor, radius - end))
    return np.pad(footprint, padding), footprint.shape[::-1], anchors[::-1]
