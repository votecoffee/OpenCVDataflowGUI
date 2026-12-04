"""Calibrated scalar 3D rank filters on the native uint8 and uint16 histograms."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .skimage_histogram_match import _volume_array, _volume_selection
from .skimage_regions import INSTALL

_RADIUS = NumericRange(0, 15, whole=True)
_SHIFT = NumericRange(-15, 15, whole=True)
_MAX_AXIS = 31
_MAX_HISTOGRAM_WORK = 640_000_000
_OPERATIONS = (
    "median",
    "mean",
    "minimum",
    "maximum",
    "gradient",
    "geometric_mean",
    "modal",
    "majority",
    "otsu",
    "threshold",
    "entropy",
    "equalize",
    "autolevel",
    "enhance_contrast",
    "subtract_mean",
    "noise_filter",
    "sum",
    "pop",
)
_FLOAT_OUTPUT = {"sum", "pop", "entropy"}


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


def _centered_footprint(p):
    footprint = _footprint(p)
    shift = _xyz(p["shift_xyz"], "shift_xyz", _SHIFT)
    anchors = tuple(
        size // 2 + delta for size, delta in zip(footprint.shape, shift[::-1], strict=True)
    )
    if any(not 0 <= anchor < size for size, anchor in zip(footprint.shape, anchors, strict=True)):
        raise ValidationError("Shift must keep the anchor inside the footprint", "shift_xyz")
    active = int(np.count_nonzero(footprint))
    if p["operation"] == "noise_filter":
        active -= int(footprint[anchors])
        if active == 0:
            raise ValidationError("Noise filtering needs an active neighbor beyond the anchor")
    # Pass zero shifts to the native backend. Its 3D shift_x follows the first
    # array axis (Z), while this block exposes shifts in physical XYZ index order.
    padding = []
    for size, anchor in zip(footprint.shape, anchors, strict=True):
        end = size - 1 - anchor
        radius = max(anchor, end)
        padding.append((radius - anchor, radius - end))
    return np.pad(footprint, padding), footprint.shape[::-1], anchors[::-1], active


class VolumeRankFilter(Block):
    type_id, title = "skimage.rank_volume", "Volume rank filter"
    category = block_type = "Image processing"
    subtype = "Filtering"
    description = "Compute statistics of local voxel histograms with a configurable footprint."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
        Port("output_mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("info", "data"))
    defaults = {
        "operation": "median",
        "footprint": "ellipsoid",
        "radius": 1,
        "radius_xyz": [],
        "custom_footprint": [],
        "shift_xyz": [0, 0, 0],
    }
    parameter_choices = {
        "operation": _OPERATIONS,
        "footprint": ("ellipsoid", "box", "octahedron", "cross", "custom"),
    }
    parameter_ranges = {"radius": _RADIUS}
    parameter_help = {
        "operation": "Native rank operator. Pop counts contributing samples.",
        "radius": "Common footprint radius in voxels for a preset shape.",
        "radius_xyz": "Optional integer radii in X, Y, Z voxel order for a preset.",
        "custom_footprint": "Nested 0/1 array in Z, Y, X order, up to 31 cells per axis.",
        "shift_xyz": "Offset from the floor-centered footprint anchor in X, Y, Z order.",
    }
    input_help = {
        "image": "Scalar 3D uint8 or uint16 SimpleITK image.",
        "mask": "Selects which source voxels contribute to the neighborhood histograms.",
        "output_mask": "Optional write selection. The response is zero outside this mask.",
    }
    output_help = {
        "image": "Rank-filtered volume. Sum, population and entropy use float64.",
        "info": "Footprint, anchor, histogram size and selection details.",
    }
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        _centered_footprint(self.parameters if parameters is None else parameters)

    def process(self, inputs):
        p = self.parameters
        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        if values.dtype not in (np.uint8, np.uint16):
            raise ValidationError("Rank filtering requires a uint8 or uint16 scalar volume")
        neighbors = _volume_selection(inputs.get("mask"), source, sitk)
        selection = _volume_selection(inputs.get("output_mask"), source, sitk)
        footprint, shape, anchors, active = _centered_footprint(p)
        bins = 256 if values.dtype == np.uint8 else max(3, int(values.max())) + 1
        work = values.size * (bins + footprint.size)
        if work > _MAX_HISTOGRAM_WORK:
            raise ValidationError("Volume, footprint and histogram bins exceed the rank work limit")

        try:
            from skimage.filters import rank
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        operation = p["operation"]
        output = np.empty(values.shape, dtype=np.float64) if operation in _FLOAT_OUTPUT else None
        # The Cython input buffer requires writable memory. Keep SimpleITK pixels private.
        working = np.array(values, order="C", copy=True)
        output = getattr(rank, operation)(
            working,
            footprint,
            out=output,
            mask=None if neighbors is None else neighbors.astype(np.uint8),
        )
        if selection is not None:
            output[~selection] = 0
        if not np.isfinite(output).all():
            raise ValidationError("Rank filtering produced nonfinite values")
        native = sitk.GetImageFromArray(output, isVector=False)
        set_information(native, image_metadata(source))
        info = {
            "operation": operation,
            "footprint_size_xyz": list(shape),
            "anchor_xyz": list(anchors),
            "shift_xyz": [anchor - size // 2 for anchor, size in zip(anchors, shape, strict=True)],
            "active_footprint_cells": active,
            "histogram_bins": bins,
            "output_depth": output.dtype.name,
            "contributing_voxels": values.size if neighbors is None else int(neighbors.sum()),
            "output_voxels": values.size if selection is None else int(selection.sum()),
        }
        return Result(
            {"image": MedicalImage(native, self.input_payloads["image"]), "info": info},
            message=f"Rank {operation.replace('_', ' ')} · {info['output_voxels']:,} voxels",
        )
