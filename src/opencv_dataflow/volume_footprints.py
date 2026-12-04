"""Shared volume footprints with explicit XYZ anchors and ZYX arrays."""

import numpy as np

from .parameter_validation import NumericRange, ValidationError

_RADIUS = NumericRange(0, 15, whole=True)
_SHIFT = NumericRange(-15, 15, whole=True)
_MAX_AXIS = 31
_SIZE = NumericRange(1, _MAX_AXIS, whole=True)

FOOTPRINT_DEFAULTS = {
    "footprint": "ellipsoid",
    "radius": 1,
    "radius_xyz": [],
    "size_xyz": [3, 3, 3],
    "strict_radius": True,
    "custom_footprint": [],
    "shift_xyz": [0, 0, 0],
}
FOOTPRINT_CHOICES = {
    "footprint": ("ellipsoid", "box", "octahedron", "cross", "custom", "ball", "cuboid")
}
FOOTPRINT_RANGES = {"radius": _RADIUS}
FOOTPRINT_HELP = {
    "radius": "Common footprint radius in voxels for a preset shape.",
    "radius_xyz": "Optional integer radii in X, Y, Z order. Ball requires equal radii.",
    "size_xyz": "Cuboid edge lengths in X, Y, Z order. Three equal lengths make a cube.",
    "strict_radius": "For a single ball footprint. Turn off to extend the radius by half a voxel.",
    "custom_footprint": "Nested 0/1 array in Z, Y, X order, up to 31 cells per axis.",
    "shift_xyz": "Offset from the floor-centered footprint anchor in X, Y, Z order.",
}


def _xyz(values, field, limits):
    if not isinstance(values, list) or len(values) != 3:
        raise ValidationError("Use a list of three values in X, Y, Z order", field)
    return tuple(limits.check(value, field.replace("_", " "), field) for value in values)


def _footprint(p, morphology):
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
    if shape == "cuboid":
        size_zyx = _xyz(p["size_xyz"], "size_xyz", _SIZE)[::-1]
        return (
            np.ones(size_zyx, dtype=np.uint8)
            if morphology is None
            else morphology.footprint_rectangle(size_zyx)
        )
    radii = p["radius_xyz"]
    if isinstance(radii, list) and not radii:
        radius = _RADIUS.check(p["radius"], "Radius", "radius")
        radii = (radius,) * 3
    else:
        radii = _xyz(radii, "radius_xyz", _RADIUS)
    rx, ry, rz = radii
    if shape == "box":
        size_zyx = (2 * rz + 1, 2 * ry + 1, 2 * rx + 1)
        return (
            np.ones(size_zyx, dtype=np.uint8)
            if morphology is None
            else morphology.footprint_rectangle(size_zyx)
        )
    if shape == "ball":
        if not rx == ry == rz:
            raise ValidationError("Ball requires equal XYZ radii", "radius_xyz")
        if type(p["strict_radius"]) is not bool:
            raise ValidationError("Strict radius must be true or false", "strict_radius")
        if morphology is not None:
            return morphology.ball(rx, strict_radius=p["strict_radius"])
    if shape == "octahedron" and morphology is not None and rx == ry == rz:
        return morphology.octahedron(rx)
    z, y, x = np.ogrid[-rz : rz + 1, -ry : ry + 1, -rx : rx + 1]
    if shape == "cross":
        active = ((z == 0) & (y == 0)) | ((z == 0) & (x == 0)) | ((y == 0) & (x == 0))
    elif shape == "ball":
        limit = rx if p["strict_radius"] else rx + 0.5
        active = z**2 + y**2 + x**2 <= limit**2
    else:
        distances = (z / max(rz, 1), y / max(ry, 1), x / max(rx, 1))
        if shape == "octahedron":
            active = sum(np.abs(axis) for axis in distances) <= 1.0 + 1e-12
        else:
            active = sum(axis**2 for axis in distances) <= 1.0 + 1e-12
    return active.astype(np.uint8)


def centered_volume_footprint(p, morphology=None):
    """Build a centered ZYX stencil and XYZ geometry, including for offline validation."""
    footprint = _footprint(p, morphology)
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


def volume_decomposition(p, shape):
    """Resolve and validate morphology's decomposition mode for a footprint shape."""
    mode = p["decomposition"]
    if mode == "none":
        return mode
    if any(p["shift_xyz"]):
        raise ValidationError(
            "Use zero anchor shift with decomposition", "shift_xyz", "decomposition"
        )
    preset = p["footprint"]
    if preset in ("box", "cuboid"):
        return "separable" if any(size % 2 == 0 for size in shape) else mode
    if mode == "sequence" and preset in ("ball", "octahedron") and len(set(shape)) == 1:
        return mode
    raise ValidationError(
        "Use sequence for a ball or equal-radius octahedron, or either mode for a box or cuboid",
        "decomposition",
    )


def native_footprint_sequence(morphology, preset, shape, mode):
    if preset == "ball":
        sequence = morphology.ball(shape[0] // 2, decomposition=mode)
    elif preset == "octahedron":
        sequence = morphology.octahedron(shape[0] // 2, decomposition=mode)
    else:
        sequence = morphology.footprint_rectangle(shape[::-1], decomposition=mode)
    # Drop zero repetitions, then keep the flat stencil's floor-center anchor on even axes.
    sequence = tuple((kernel, int(count)) for kernel, count in sequence if count > 0)
    return morphology.pad_footprint(sequence, pad_end=True) if sequence else ()
