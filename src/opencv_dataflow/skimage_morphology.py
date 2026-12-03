"""scikit-image morphological reconstruction on images and scalar volumes."""

from dataclasses import replace
from math import prod

import numpy as np
from scipy.ndimage import generate_binary_structure

from .active_contours import _boundary_drawing
from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import require_same_frame
from .processing import Morphology, image_value
from .simpleitk_image import MedicalImage, require_medical, same_geometry, sitk_module
from .skimage_regions import INSTALL
from .tickets import ticket_key


def _morphology_module():
    try:
        from skimage import morphology
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return morphology


def _offset(value, shape):
    if isinstance(value, list) and not value:
        if any(size % 2 == 0 for size in shape):
            raise ValidationError("Even footprint axes require an explicit offset", "offset")
        return tuple(size // 2 for size in shape)
    if not isinstance(value, list) or len(value) != len(shape):
        raise ValidationError("Offset needs one integer per axis in X, Y, Z order", "offset")
    return tuple(
        NumericRange(0, size - 1, whole=True).check(coordinate, "Footprint offset", "offset")
        for coordinate, size in zip(reversed(value), shape, strict=True)
    )


def _check_work(shape, footprint, neighbors):
    max_size, max_axis = (2_100_000, 8192) if len(shape) == 2 else (1_000_000, 1024)
    if min(shape) < 1 or max(shape) > max_axis or prod(shape) > max_size:
        raise ValidationError(f"Reconstruction supports up to {max_size:,} samples on this grid")
    padded = prod(size + support - 1 for size, support in zip(shape, footprint, strict=True))
    if padded > max_size * 1.15 or padded * neighbors > 100_000_000:
        raise ValidationError("Reduce the grid or footprint to fit the reconstruction work limit")


def _operate(seed, mask, method, footprint, offset):
    if seed.shape != mask.shape:
        raise ValidationError("Reconstruction seed and mask must have matching dimensions")
    neighbors = int(np.count_nonzero(footprint)) - int(footprint[offset])
    # scikit-image 0.26 rejects a normal coordinate vector in its explicit offset path.
    # Pad around the requested origin so the native centered path uses the same neighbors.
    padding = []
    for size, origin in zip(footprint.shape, offset, strict=True):
        end = size - 1 - origin
        half = max(origin, end)
        padding.append((half - origin, half - end))
    native_shape = tuple(
        size + before + after
        for size, (before, after) in zip(footprint.shape, padding, strict=True)
    )
    _check_work(mask.shape, native_shape, neighbors)
    for values in (seed, mask):
        if not np.isfinite(values).all():
            raise ValidationError("Reconstruction seed and mask must be finite")
        if (
            values.dtype.kind in "iu"
            and values.dtype.itemsize == 8
            and (int(values.min()) < -(2**53) or int(values.max()) > 2**53)
        ):
            raise ValidationError(
                "64-bit integer intensities must be within ±2^53 for exact results"
            )
    source, limit = (values.astype(np.float64, copy=False) for values in (seed, mask))
    if method == "dilation" and np.any(source > limit):
        raise ValidationError("Dilation requires seed ≤ mask at every sample")
    if method == "erosion" and np.any(source < limit):
        raise ValidationError("Erosion requires seed ≥ mask at every sample")
    native = _morphology_module()
    if neighbors:
        wide = native.reconstruction(
            source, limit, method=method, footprint=np.pad(footprint, padding)
        )
    else:
        wide = source
    output = wide.astype(np.result_type(seed.dtype, mask.dtype), copy=True)
    changed = wide != source
    return (
        output,
        changed,
        {
            "method": method,
            "changed_samples": int(np.count_nonzero(changed)),
            "footprint_shape": list(footprint.shape),
            "offset": list(reversed(offset)),
        },
    )


class _Reconstruction(Block):
    category = block_type = "Image processing"
    subtype = "Morphology"
    payload_reference = "mask"
    process_inputs_readonly = preview_safe = parallel_safe = True
    parameter_help = {
        "method": "Dilation grows high values up to the mask. Erosion lowers values to the mask.",
        "offset": "Footprint origin in X, Y, Z order. Empty uses the center of an odd footprint.",
    }

    def _check_tickets(self):
        seed, mask = (self.input_payloads[name].get("ticket") for name in ("seed", "mask"))
        if seed is not None and mask is not None and ticket_key(seed) != ticket_key(mask):
            raise ValidationError("Reconstruction seed and mask have different tickets")


class Reconstruction(_Reconstruction):
    type_id, title = "skimage.reconstruction", "Morphological reconstruction (scikit-image)"
    supports_kernel_editor = True
    kernel_matrix = staticmethod(Morphology.kernel_matrix)
    inputs = (Port("seed"), Port("mask"))
    outputs = (Port("image"), Port("changed", visual_type="mask"), Port("info", "data"))
    defaults = {
        "method": "dilation",
        "shape": "rect",
        "kernel": 3,
        "kernel_y": 0,
        "shape_anchor": [-1, -1],
        "custom_kernel": [],
        "offset": [],
        "alignment": "same_frame",
    }
    parameter_choices = {
        "method": ("dilation", "erosion"),
        "shape": Morphology.parameter_choices["shape"],
        "alignment": ("same_frame", "pixel_grid"),
    }
    parameter_ranges = {
        "kernel": NumericRange(1, 31, whole=True),
        "kernel_y": NumericRange(0, 31, whole=True),
    }
    parameter_help = {
        **_Reconstruction.parameter_help,
        "alignment": "Pixel grid accepts an independently loaded, pixel-aligned seed.",
    }
    input_help = {
        "seed": "Monochrome marker image with intensities in the same units as the mask.",
        "mask": "Monochrome intensity constraint. Owns the output frame and ticket.",
    }

    def _footprint(self, p):
        try:
            footprint = self.kernel_matrix(p)
        except (TypeError, ValueError) as exc:
            raise ValidationError(str(exc), "shape") from exc
        if max(footprint.shape) > 31:
            raise ValidationError("Reconstruction footprints support up to 31 × 31 cells", "shape")
        return footprint, _offset(p["offset"], footprint.shape)

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        self._footprint(self.parameters if parameters is None else parameters)

    def process(self, inputs):
        seed, mask = inputs["seed"], inputs["mask"]
        if self.parameters["alignment"] == "same_frame":
            message = "Reconstruction seed and mask must share an image coordinate frame"
            try:
                require_same_frame((seed, mask), message=message)
            except ValueError as exc:
                raise ValidationError(message) from exc
            self._check_tickets()
        seed, mask = (
            image_value(seed, require_finite=False),
            image_value(mask, require_finite=False),
        )
        if seed.ndim != 2 or mask.ndim != 2:
            raise ValidationError("Reconstruction requires grayscale seed and mask images")
        footprint, offset = self._footprint(self.parameters)
        image, changed, info = _operate(seed, mask, self.parameters["method"], footprint, offset)
        changed = changed.astype(np.uint8) * 255
        drawings = (
            {"changed": replace(_boundary_drawing(changed), source="mask")}
            if self.generate_graphics
            else {}
        )
        return Result(
            {"image": image, "changed": changed, "info": info},
            drawings=drawings,
            message=f"Reconstructed {info['changed_samples']} pixels",
        )


class ReconstructionVolume(_Reconstruction):
    type_id, title = "skimage.reconstruction_volume", "Morphological reconstruction volume"
    inputs = (Port("seed", "sitk"), Port("mask", "sitk"))
    outputs = (Port("image", "sitk"), Port("changed", "sitk"), Port("info", "data"))
    defaults = {
        "method": "dilation",
        "connectivity": "26",
        "custom_footprint": [],
        "offset": [],
        "alignment": "same_ticket",
    }
    parameter_choices = {
        "method": ("dilation", "erosion"),
        "connectivity": ("6", "18", "26", "custom"),
        "alignment": ("same_ticket", "physical_grid"),
    }
    parameter_help = {
        **_Reconstruction.parameter_help,
        "connectivity": "Face, face/edge, or face/edge/corner adjacency in voxel indices.",
        "custom_footprint": "0/1 grid in slice, row, column order, up to 15 cells per axis.",
        "alignment": "Physical grid permits an independently loaded seed on the same geometry.",
    }
    input_help = {
        "seed": "Scalar 3D SimpleITK marker volume on the same grid.",
        "mask": "Scalar 3D intensity constraint. Owns the output geometry and ticket.",
    }

    @staticmethod
    def _footprint(p):
        if p["connectivity"] != "custom":
            rank = ("6", "18", "26").index(p["connectivity"]) + 1
            footprint = generate_binary_structure(3, rank)
        else:
            try:
                footprint = np.asarray(p["custom_footprint"])
            except ValueError as exc:
                raise ValidationError(
                    "Custom footprint must be a rectangular voxel grid", "custom_footprint"
                ) from exc
            if (
                footprint.ndim != 3
                or not all(1 <= size <= 15 for size in footprint.shape)
                or not np.isin(footprint, (0, 1)).all()
                or not footprint.any()
            ):
                raise ValidationError(
                    "Custom footprint needs an active 0/1 grid up to 15 voxels per axis",
                    "custom_footprint",
                )
        return footprint, _offset(p["offset"], footprint.shape)

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        self._footprint(self.parameters if parameters is None else parameters)

    def process(self, inputs):
        seed, mask = (require_medical(inputs[name]) for name in ("seed", "mask"))
        if any(
            value.GetDimension() != 3
            or value.GetNumberOfComponentsPerPixel() != 1
            or "vector" in value.GetPixelIDTypeAsString().lower()
            for value in (seed, mask)
        ):
            raise ValidationError("Reconstruction volume requires scalar 3D seed and mask images")
        if not same_geometry(seed, mask):
            raise ValidationError("Reconstruction seed and mask must share the physical grid")
        if self.parameters["alignment"] == "same_ticket":
            self._check_tickets()
        sitk = sitk_module()
        footprint, offset = self._footprint(self.parameters)
        image, changed, info = _operate(
            sitk.GetArrayViewFromImage(seed),
            sitk.GetArrayViewFromImage(mask),
            self.parameters["method"],
            footprint,
            offset,
        )

        def wrap(values):
            native = sitk.GetImageFromArray(values)
            native.CopyInformation(mask)
            return MedicalImage(native, self.input_payloads["mask"].copy())

        return Result(
            {"image": wrap(image), "changed": wrap(changed.astype(np.uint8)), "info": info},
            message=f"Reconstructed {info['changed_samples']} voxels",
        )
