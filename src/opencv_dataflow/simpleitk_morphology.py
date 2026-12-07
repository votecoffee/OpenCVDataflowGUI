"""Morphology and connected components on calibrated medical images."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import (
    MAX_SAMPLES,
    MedicalImage,
    check_allocation,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)
from .simpleitk_label_data import MAX_LABELS, aligned_medical_input, chunks, require_integer_labels

_FILTERS = {
    "erode": ("Erode", "erosion"),
    "dilate": ("Dilate", "dilation"),
    "open": ("MorphologicalOpening", "opening"),
    "close": ("MorphologicalClosing", "closing"),
}
_KERNELS = {"ball": "sitkBall", "box": "sitkBox", "cross": "sitkCross"}
_MAX_RADIUS = 64
_MAX_FOOTPRINT_WORK = 500_000_000
_MASK = Port("mask", "sitk", required=False, required_when_connected=True)
_FOREGROUND_DEFAULTS = {"foreground": "nonzero", "foreground_value": 1}
_FOREGROUND_HELP = {
    "foreground": "Treat every nonzero sample or only the selected value as foreground.",
    "foreground_value": "Source sample value for single-value foreground selection.",
}


def _radii(value, units):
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


def _footprint(radii, extent, spacing, shape):
    ranges = [np.arange(-size, size + 1, dtype=np.float64) for size in extent[::-1]]
    offsets = np.meshgrid(*ranges, indexing="ij", sparse=True)
    if shape == "box":
        return np.ones(tuple(2 * extent[::-1] + 1), bool)
    if shape == "cross":
        return sum((axis != 0).astype(np.uint8) for axis in offsets) <= 1
    distances = sum(
        (axis * (step / radius)) ** 2
        for axis, step, radius, size in zip(
            offsets, spacing[::-1], radii[::-1], extent[::-1], strict=True
        )
        if size > 0
    )
    # Include samples on the physical ellipse within rounding precision.
    return np.broadcast_to(distances <= 1 + 8 * np.finfo(float).eps, tuple(2 * extent[::-1] + 1))


def _operate_native(samples, extent, operation, kernel, mode):
    sitk = sitk_module()
    family = "Binary" if mode == "binary" else "Grayscale"
    operator = getattr(sitk, family + _FILTERS[operation][0] + "ImageFilter")()
    operator.SetKernelRadius(extent.tolist())
    operator.SetKernelType(getattr(sitk, _KERNELS[kernel]))
    if mode == "binary":
        operator.SetForegroundValue(1)
    if hasattr(operator, "SetSafeBorder"):
        operator.SetSafeBorder(False)
    return sitk.GetArrayFromImage(operator.Execute(sitk.GetImageFromArray(samples)))


def _operate_physical(samples, extent, radii, spacing, operation, kernel, mode, passes):
    from scipy import ndimage

    footprint = _footprint(radii, extent, spacing, kernel)
    if samples.size * int(np.count_nonzero(footprint)) * passes > _MAX_FOOTPRINT_WORK:
        raise ValidationError("Physical kernel work limit exceeded; use a smaller radius or volume")
    suffix = _FILTERS[operation][1]
    if mode == "binary":
        return getattr(ndimage, f"binary_{suffix}")(samples, structure=footprint).astype(np.uint8)
    if samples.dtype.kind in "iu" and samples.dtype.itemsize == 8:
        if int(samples.min()) < -(2**53) or int(samples.max()) > 2**53:
            raise ValidationError("Physical grayscale morphology requires integers within ±2^53")
    return getattr(ndimage, f"grey_{suffix}")(samples, footprint=footprint, mode="nearest")


class _MedicalMorphologyTool(Block):
    category, block_type = "SimpleITK", "Image processing"
    inputs = (Port("image", "sitk"), _MASK)
    payload_reference = "image"

    def _samples(self, inputs):
        sitk = sitk_module()
        image = require_medical(inputs["image"])
        if image.GetPixelIDTypeAsString().startswith("vector"):
            raise ValidationError("Use a scalar medical image", "image")
        values = sitk.GetArrayViewFromImage(image)
        flat = values.reshape(-1)
        if flat.dtype.kind == "f" and any(not np.isfinite(flat[s]).all() for s in chunks(flat)):
            raise ValidationError("Image samples must be finite", "image")
        return image, values

    def _mask(self, image, inputs):
        if "mask" not in inputs:
            return None
        native = aligned_medical_input(self, image, inputs, "mask")
        require_integer_labels(native, "mask")
        return sitk_module().GetArrayViewFromImage(native) != 0

    def _binary(self, values):
        selection = (
            values != 0
            if self.parameters["foreground"] == "nonzero"
            else values == self.parameters["foreground_value"]
        )
        return selection.astype(np.uint8)

    def _wrap(self, image, source):
        set_information(image, image_metadata(source))
        return MedicalImage(image, self.input_payloads["image"])


class MedicalMorphology(_MedicalMorphologyTool):
    type_id, title, subtype = "sitk.morphology", "Medical image morphology", "Processing"
    description = "Apply binary or grayscale morphology with voxel or physical kernel radii."
    outputs = (Port("image", "sitk"), Port("info", "data"))
    defaults = {
        **_FOREGROUND_DEFAULTS,
        "mode": "binary",
        "operation": "open",
        "kernel_shape": "ball",
        "radius_xyz": [1],
        "radius_units": "voxel",
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "foreground": ("nonzero", "value"),
        "mode": ("binary", "grayscale"),
        "operation": tuple(_FILTERS),
        "kernel_shape": tuple(_KERNELS),
        "radius_units": ("voxel", "physical"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {"foreground_value": NumericRange()}
    parameter_help = {
        **_FOREGROUND_HELP,
        "kernel_shape": "Ball, box or axis cross.",
        "radius_xyz": "Radius along each native axis, or one radius for all axes.",
        "radius_units": "Use whole voxel radii or sample a footprint in the source physical units.",
        "input_alignment": "Match mask grid. Same ticket mode also matches known tickets.",
    }
    input_help = {"mask": "Optional integer mask. Nonzero samples select where to write results."}
    parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _radii(p["radius_xyz"], p["radius_units"])

    def process(self, inputs):
        source, values = self._samples(inputs)
        mask = self._mask(source, inputs)
        p = self.parameters
        radii = _radii(p["radius_xyz"], p["radius_units"])
        if radii.size == 1:
            radii = np.repeat(radii, values.ndim)
        if radii.size != values.ndim:
            raise ValidationError(
                "Radius must have one value or match the image dimension", "radius_xyz"
            )
        spacing = np.array(source.GetSpacing())
        physical = p["radius_units"] == "physical"
        with np.errstate(over="ignore"):
            steps = np.nextafter(radii / spacing, np.inf) if physical else radii
        if not np.isfinite(steps).all() or np.any(np.floor(steps) > _MAX_RADIUS):
            raise ValidationError(
                f"Effective radii must not exceed {_MAX_RADIUS} voxels", "radius_xyz"
            )
        extent = np.floor(steps).astype(int)
        binary = p["mode"] == "binary"
        original = self._binary(values) if binary else values
        passes = 2 if p["operation"] in ("open", "close") else 1
        padding = (passes * extent[::-1]).tolist()
        padded_shape = [n + 2 * pad for n, pad in zip(values.shape, padding, strict=True)]
        check_allocation(padded_shape, 1, original.dtype.itemsize)
        padded = np.pad(
            original, [(pad, pad) for pad in padding], mode="constant" if binary else "edge"
        )
        if physical:
            filtered = _operate_physical(
                padded, extent, radii, spacing, p["operation"], p["kernel_shape"], p["mode"], passes
            )
        else:
            filtered = _operate_native(padded, extent, p["operation"], p["kernel_shape"], p["mode"])
        crop = tuple(slice(pad, pad + n) for n, pad in zip(values.shape, padding, strict=True))
        filtered = filtered[crop]
        if mask is not None:
            filtered = np.where(mask, filtered, original)
        output = sitk_module().GetImageFromArray(filtered)
        return Result(
            {
                "image": self._wrap(output, source),
                "info": {
                    "implementation": "physical_footprint" if physical else "simpleitk",
                    "radius_units": p["radius_units"],
                    "radius_xyz": radii.tolist(),
                    "effective_voxel_extent_xyz": extent.tolist(),
                },
            },
            payloads={"info": {}},
        )


class MedicalConnectedComponents(_MedicalMorphologyTool):
    type_id = "sitk.connected_components"
    title, subtype = "Label medical connected components", "Segmentation"
    description = "Label 2D or 3D foreground and optionally remove small components."
    outputs = (Port("labels", "sitk"), Port("count", "integer"), Port("info", "data"))
    defaults = {
        **_FOREGROUND_DEFAULTS,
        "connectivity": "face",
        "ordering": "size",
        "minimum_samples": 1,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "foreground": ("nonzero", "value"),
        "connectivity": ("face", "full"),
        "ordering": ("size", "scan"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {
        "foreground_value": NumericRange(),
        "minimum_samples": NumericRange(1, MAX_SAMPLES, whole=True),
    }
    parameter_help = {
        **_FOREGROUND_HELP,
        "connectivity": "Face uses 4 or 6 neighbors. Full uses 8 or 26 neighbors.",
        "ordering": "Relabel by descending component size or keep native scan order.",
        "minimum_samples": "Discard components with fewer pixels or voxels.",
        "input_alignment": "Match mask grid. Same ticket mode also matches known tickets.",
    }
    input_help = {"mask": "Optional integer mask. Zero-mask samples become background."}
    parallel_safe = process_inputs_readonly = True

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        source, values = self._samples(inputs)
        samples = self._binary(values)
        mask = self._mask(source, inputs)
        if mask is not None:
            samples[~mask] = 0
        binary = sitk.GetImageFromArray(samples)
        components = sitk.ConnectedComponentImageFilter()
        components.SetFullyConnected(p["connectivity"] == "full")
        labels = components.Execute(binary)
        relabel = sitk.RelabelComponentImageFilter()
        relabel.SetSortByObjectSize(p["ordering"] == "size")
        relabel.SetMinimumObjectSize(int(p["minimum_samples"]))
        output = relabel.Execute(labels)
        count = int(relabel.GetNumberOfObjects())
        total = int(components.GetObjectCount())
        sizes = list(relabel.GetSizeOfObjectsInPixels()) if count <= MAX_LABELS else None
        info = {
            "input_count": total,
            "retained_count": count,
            "removed_count": total - count,
            "samples_by_label": sizes,
        }
        return Result(
            {"labels": self._wrap(output, source), "count": count, "info": info},
            payloads={"info": {}, "count": {}},
            message=f"Retained {count} of {total} components",
        )
