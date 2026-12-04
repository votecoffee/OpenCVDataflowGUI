"""scikit-image reconstruction, size cleanup, and intensity extrema."""

from abc import ABC, abstractmethod
from dataclasses import replace
from math import ceil, prod

import numpy as np
from scipy.ndimage import binary_propagation, generate_binary_structure

from .active_contours import _boundary_drawing
from .core import Block, Port, Result
from .label_measurement import MAX_LABEL_PIXELS, check_label_plane
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, require_same_frame
from .processing import Morphology, image_value
from .selection import selection_mask
from .simpleitk_image import MedicalImage, require_medical, same_geometry, sitk_module
from .skimage_regions import INSTALL
from .tickets import ticket_key

_IMAGE_SELECTION_INPUTS = (
    Port("image"),
    Port("mask", required=False, visual_type="mask", required_when_connected=True),
    Port("region", "data", required=False, visual_type="region", required_when_connected=True),
)
_KERNEL_DEFAULTS = {
    "shape": "rect",
    "kernel": 3,
    "kernel_y": 0,
    "shape_anchor": [-1, -1],
    "custom_kernel": [],
}
_KERNEL_RANGES = {
    "kernel": NumericRange(1, 31, whole=True),
    "kernel_y": NumericRange(0, 31, whole=True),
}
_MAX_EXTREMA_POINTS = 100_000


def _morphology_module():
    try:
        from skimage import morphology
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return morphology


def _image_footprint(parameters):
    try:
        footprint = Morphology.kernel_matrix(parameters)
    except (TypeError, ValueError) as exc:
        raise ValidationError(str(exc), "shape") from exc
    if max(footprint.shape) > 31:
        raise ValidationError("Footprints support up to 31 × 31 cells", "shape")
    return footprint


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
        raise ValidationError(f"Morphology supports up to {max_size:,} samples on this grid")
    padded = prod(size + support - 1 for size, support in zip(shape, footprint, strict=True))
    if padded > max_size * 1.15 or padded * neighbors > 100_000_000:
        raise ValidationError("Reduce the grid or footprint to fit the morphology work limit")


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
        **_KERNEL_DEFAULTS,
        "method": "dilation",
        "offset": [],
        "alignment": "same_frame",
    }
    parameter_choices = {
        "method": ("dilation", "erosion"),
        "shape": Morphology.parameter_choices["shape"],
        "alignment": ("same_frame", "pixel_grid"),
    }
    parameter_ranges = _KERNEL_RANGES
    parameter_help = {
        **_Reconstruction.parameter_help,
        "alignment": "Pixel grid accepts an independently loaded, pixel-aligned seed.",
    }
    input_help = {
        "seed": "Monochrome marker image with intensities in the same units as the mask.",
        "mask": "Monochrome intensity constraint. Owns the output frame and ticket.",
    }

    def _footprint(self, p):
        footprint = _image_footprint(p)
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


class _SizeCleanup(Block):
    category = block_type = "Image processing"
    subtype = "Morphology"
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    inputs = _IMAGE_SELECTION_INPUTS
    defaults = {
        "input_mode": "binary",
        "background_label": 0,
        "max_size": 64,
        "connectivity": "4",
    }
    parameter_choices = {"input_mode": ("binary", "labels"), "connectivity": ("4", "8")}
    parameter_ranges = {
        "background_label": NumericRange(-(2**31), 2**31 - 1, whole=True),
        "max_size": NumericRange(0, MAX_LABEL_PIXELS, whole=True),
    }
    parameter_help = {
        "input_mode": "Binary uses nonzero pixels as foreground. Labels uses the configured "
        "background ID and ignores excluded -1 pixels.",
        "background_label": "Label mode only. Set to -1 when zero is a foreground ID.",
        "max_size": "Change components with this many pixels or fewer. Zero makes no changes.",
        "connectivity": "4 joins edge-adjacent pixels. 8 also joins diagonals.",
    }
    input_help = {
        "image": "A single-channel integer mask or label plane. Choose how to interpret it.",
        "mask": "Optional area allowed to change. Sizes and connectivity use the full input.",
        "region": "Optional area allowed to change, intersected with a wired mask.",
    }

    def _read(self, inputs):
        source = inputs["image"]
        values = np.asarray(source)
        if values.dtype == np.bool_:
            values = values.astype(np.uint8)
        check_label_plane(values)
        if self.parameters["input_mode"] == "labels":
            background = int(self.parameters["background_label"])
            excluded = values == -1 if background != -1 else np.zeros(values.shape, dtype=bool)
            foreground = (values != background) & ~excluded
        else:
            foreground, excluded = values != 0, np.zeros(values.shape, dtype=bool)
        selected = selection_mask(inputs, source)
        return values, foreground, excluded, selected

    @staticmethod
    def _stats(foreground, changed):
        return {
            "foreground_pixels": int(np.count_nonzero(foreground)),
            "changed_pixels": int(np.count_nonzero(changed)),
        }


class RemoveSmallObjects(_SizeCleanup):
    type_id, title = "skimage.remove_small_objects", "Remove small objects"
    outputs = (
        Port("mask", visual_type="mask"),
        Port("removed", visual_type="mask"),
        Port("labels", required=False),
        Port("info", "data"),
    )
    parameter_help = {
        **_SizeCleanup.parameter_help,
        "input_mode": "Binary finds connected objects. Labels counts all pixels with each ID "
        "together and preserves retained IDs.",
        "connectivity": "Binary objects use 4 or 8 neighbors. Label mode groups by ID.",
    }

    def process(self, inputs):
        values, foreground, _, selection = self._read(inputs)
        p, morphology = self.parameters, _morphology_module()
        labeled = p["input_mode"] == "labels"
        if labeled:
            # Native bincount indexes by ID. Compact only the working IDs, keeping originals
            # for output. Start at 2 to avoid its single-label ambiguity diagnostic.
            _, inverse = np.unique(values[foreground], return_inverse=True)
            native = np.zeros(values.shape, dtype=np.int32)
            native[foreground] = inverse + 2
        else:
            native = foreground
        cleaned = morphology.remove_small_objects(
            native, max_size=int(p["max_size"]), connectivity=1 if p["connectivity"] == "4" else 2
        )
        removed = foreground & (cleaned == 0)
        if selection is not None:
            removed &= selection != 0
        kept = foreground & ~removed
        labels = (
            np.where(removed, int(p["background_label"]), values.astype(np.int32))
            if labeled
            else NO_VALUE
        )
        removed_image = removed.astype(np.uint8) * 255
        info = self._stats(kept, removed)
        return Result(
            {
                "mask": kept.astype(np.uint8) * 255,
                "removed": removed_image,
                "labels": labels,
                "info": info,
            },
            drawings={"removed": _boundary_drawing(removed_image)}
            if self.generate_graphics
            else {},
            message=f"Removed {info['changed_pixels']} object pixels",
        )


class RemoveSmallHoles(_SizeCleanup):
    type_id, title = "skimage.remove_small_holes", "Fill small holes (scikit-image)"
    outputs = (
        Port("mask", visual_type="mask"),
        Port("filled", visual_type="mask"),
        Port("info", "data"),
    )
    defaults = {**_SizeCleanup.defaults, "border_policy": "enclosed"}
    parameter_choices = {
        **_SizeCleanup.parameter_choices,
        "border_policy": ("enclosed", "include_border"),
    }
    parameter_help = {
        **_SizeCleanup.parameter_help,
        "input_mode": "Convert an integer mask or label image to binary foreground before filling.",
        "connectivity": "Connectivity of background pixels determines each hole's size.",
        "border_policy": "Enclosed protects background connected to the image border or excluded "
        "pixels. Include border lets small edge-connected components qualify too.",
    }

    def process(self, inputs):
        _, foreground, excluded, selection = self._read(inputs)
        p = self.parameters
        connectivity = 1 if p["connectivity"] == "4" else 2
        background = ~foreground
        candidate = _morphology_module().remove_small_holes(
            foreground, max_size=int(p["max_size"]), connectivity=connectivity
        )
        filled = candidate & background & ~excluded
        if p["border_policy"] == "enclosed" and filled.any():
            exterior = excluded.copy()
            exterior[[0, -1], :] = background[[0, -1], :]
            exterior[:, [0, -1]] = background[:, [0, -1]]
            filled &= ~binary_propagation(
                exterior, structure=generate_binary_structure(2, connectivity), mask=background
            )
        if selection is not None:
            filled &= selection != 0
        output = foreground | filled
        filled_image = filled.astype(np.uint8) * 255
        info = self._stats(output, filled)
        return Result(
            {"mask": output.astype(np.uint8) * 255, "filled": filled_image, "info": info},
            drawings={"filled": _boundary_drawing(filled_image)} if self.generate_graphics else {},
            message=f"Filled {info['changed_pixels']} background pixels",
        )


def _extrema_neighbor_count(footprint):
    center = tuple(size // 2 for size in footprint.shape)
    neighbors = int(np.count_nonzero(footprint)) - int(footprint[center])
    if not neighbors:
        raise ValidationError("Extrema footprints need an active neighbor beyond center", "shape")
    return neighbors


class _Extrema(Block, ABC):
    category = block_type = "Image processing"
    subtype = "Morphology"
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    supports_kernel_editor = True
    kernel_matrix = staticmethod(Morphology.kernel_matrix)
    inputs = _IMAGE_SELECTION_INPUTS
    outputs = (Port("mask", visual_type="mask"), Port("pixel_count", "integer"), Port("image"))
    parameter_choices = {"shape": Morphology.parameter_choices["shape"]}
    input_help = {
        "image": "A finite 2D grayscale intensity image. Intensities remain in source units.",
        "mask": "Optional output selection. Extrema are evaluated on the full image.",
        "region": "Optional output selection, intersected with a wired mask.",
    }

    @abstractmethod
    def _neighborhood(self, parameters):
        """Return the footprint used by the extremum operator."""

    @abstractmethod
    def _detect(self, samples, footprint):
        """Return a boolean or 0/1 image of qualifying plateau pixels."""

    def process(self, inputs):
        source = inputs["image"]
        samples = image_value(source, require_finite=False)
        if samples.ndim != 2:
            raise ValidationError("Extrema require a grayscale image")
        footprint = self._neighborhood(self.parameters)
        _check_work(samples.shape, footprint.shape, _extrema_neighbor_count(footprint))
        if not np.isfinite(samples).all():
            raise ValidationError("Extrema intensities must be finite")
        selection = selection_mask(inputs, source)
        mask = self._detect(samples, footprint).astype(np.uint8, copy=False) * np.uint8(255)
        if selection is not None:
            mask[selection == 0] = 0
        count = int(np.count_nonzero(mask))
        drawings = {"extrema": _boundary_drawing(mask)} if self.generate_graphics else {}
        return Result(
            {"mask": mask, "pixel_count": count, "image": source},
            drawings=drawings,
            message=f"{count} pixels in qualifying plateaus",
        )


class _HeightExtrema(_Extrema):
    def _neighborhood(self, parameters):
        footprint = _image_footprint(parameters)
        if any(size % 2 == 0 for size in footprint.shape):
            raise ValidationError("Extrema footprints need odd width and height", "shape")
        return footprint

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if float(p[self.limit_parameter]) <= 0:
            raise ValidationError(
                "Use a positive minimum " + self.limit_parameter, self.limit_parameter
            )
        _extrema_neighbor_count(self._neighborhood(p))

    def _detect(self, samples, footprint):
        if samples.min() < -1e12 or samples.max() > 1e12:
            raise ValidationError("Height-based extrema intensities must be within ±1e12")
        threshold = float(self.parameters[self.limit_parameter])
        morphology = _morphology_module()
        if samples.dtype.kind in "iu":
            # Widen signed samples before the native intensity range and shift calculations.
            # Integer prominence is discrete, so a fractional threshold rounds upward.
            work = samples.astype(np.int32)
            threshold = ceil(threshold)
        else:
            work = samples.astype(np.float64, copy=False)
        operator = getattr(morphology, self.native_function)
        return operator(work, threshold, footprint=footprint)


class HMaxima(_HeightExtrema):
    type_id, title = "skimage.h_maxima", "H-maxima (peak height)"
    native_function, limit_parameter = "h_maxima", "height"
    defaults = {**_KERNEL_DEFAULTS, "height": 1.0}
    parameter_ranges = {**_KERNEL_RANGES, "height": NumericRange(0, 2e12)}
    parameter_help = {
        "height": "Minimum positive peak height in source intensity units, inclusive.",
    }


class HMinima(_HeightExtrema):
    type_id, title = "skimage.h_minima", "H-minima (basin depth)"
    native_function, limit_parameter = "h_minima", "depth"
    defaults = {**_KERNEL_DEFAULTS, "depth": 1.0}
    parameter_ranges = {**_KERNEL_RANGES, "depth": NumericRange(0, 2e12)}
    parameter_help = {
        "depth": "Minimum positive basin depth in source intensity units, inclusive.",
    }


class _LocalExtrema(_Extrema):
    outputs = (*_Extrema.outputs, Port("points", "data", required=False))
    defaults = {
        **_KERNEL_DEFAULTS,
        "connectivity": "8",
        "allow_borders": True,
        "emit_points": False,
    }
    parameter_choices = {
        **_Extrema.parameter_choices,
        "connectivity": ("4", "8", "footprint"),
    }
    parameter_ranges = _KERNEL_RANGES
    parameter_help = {
        "connectivity": "4 joins edge neighbors. 8 also joins diagonals. "
        "Footprint uses the kernel editor's symmetric 3 × 3 neighborhood.",
        "allow_borders": "Include qualifying plateaus that touch the image border.",
        "emit_points": "Also emit row-major [x,y] coordinates, up to 100,000 selected pixels.",
    }

    def _neighborhood(self, parameters):
        mode = parameters["connectivity"]
        if mode != "footprint":
            return generate_binary_structure(2, 1 if mode == "4" else 2)
        footprint = _image_footprint(parameters)
        if footprint.shape != (3, 3):
            raise ValidationError("Local extrema need a 3 × 3 footprint", "shape")
        if not np.array_equal(footprint, footprint[::-1, ::-1]):
            raise ValidationError("Local extrema need a symmetric footprint", "shape")
        return footprint

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        for name in ("allow_borders", "emit_points"):
            if type(p[name]) is not bool:
                raise ValidationError("Use an on/off value", name)
        _extrema_neighbor_count(self._neighborhood(p))

    def _detect(self, samples, footprint):
        allow_borders = self.parameters["allow_borders"]
        operator = getattr(_morphology_module(), self.native_function)
        if not allow_borders and min(samples.shape) < 3:
            return np.zeros(samples.shape, dtype=bool)
        return operator(samples, footprint=footprint, allow_borders=allow_borders)

    def process(self, inputs):
        result = super().process(inputs)
        points = NO_VALUE
        if self.parameters["emit_points"]:
            if result.outputs["pixel_count"] > _MAX_EXTREMA_POINTS:
                raise ValidationError(
                    "Narrow the selection or turn off points to fit the coordinate limit",
                    "emit_points",
                )
            y, x = np.nonzero(result.outputs["mask"])
            points = np.column_stack((x, y)).tolist()
        result.outputs["points"] = points
        return result


class LocalMaxima(_LocalExtrema):
    type_id, title = "skimage.local_maxima", "Local maxima (bright plateaus)"
    native_function = "local_maxima"


class LocalMinima(_LocalExtrema):
    type_id, title = "skimage.local_minima", "Local minima (dark plateaus)"
    native_function = "local_minima"
