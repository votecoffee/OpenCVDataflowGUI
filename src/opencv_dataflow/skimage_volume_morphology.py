"""Native flat morphology and thinning for scalar calibrated volumes."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .skimage_histogram_match import _volume_array, _volume_selection
from .skimage_regions import INSTALL
from .volume_footprints import (
    FOOTPRINT_CHOICES,
    FOOTPRINT_DEFAULTS,
    FOOTPRINT_HELP,
    FOOTPRINT_RANGES,
    centered_volume_footprint,
    native_footprint_sequence,
    volume_decomposition,
)

_OPERATIONS = ("erosion", "dilation", "opening", "closing")
_BORDERS = ("reflect", "constant", "nearest", "mirror", "wrap", "max", "min", "ignore")
_MAX_MORPHOLOGY_WORK = 240_000_000


def _border_value(p, dtype):
    value = float(p["cval"])
    if p["mode"] != "constant":
        return 0.0
    if dtype.kind == "b":
        return float(value != 0)
    limits = np.iinfo(dtype) if dtype.kind in "iu" else np.finfo(dtype)
    if not limits.min <= value <= limits.max or (dtype.kind in "iu" and not value.is_integer()):
        raise ValidationError(f"Constant border sample must fit {dtype.name} storage", "cval")
    return value


class VolumeMorphology(Block):
    type_id, title = "skimage.morphology_volume", "Volume morphology"
    category = block_type = "Image processing"
    subtype = "Morphology"
    description = "Erode, dilate, open or close a scalar calibrated volume with a flat footprint."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("info", "data"))
    defaults = {
        **FOOTPRINT_DEFAULTS,
        "decomposition": "none",
        "operation": "erosion",
        "input_mode": "grayscale",
        "mode": "reflect",
        "cval": 0.0,
        "outside_selection": "preserve",
    }
    parameter_choices = {
        **FOOTPRINT_CHOICES,
        "decomposition": ("none", "sequence", "separable"),
        "operation": _OPERATIONS,
        "input_mode": ("grayscale", "binary"),
        "mode": _BORDERS,
        "outside_selection": ("preserve", "zero"),
    }
    parameter_ranges = {**FOOTPRINT_RANGES, "cval": NumericRange()}
    parameter_help = {
        **FOOTPRINT_HELP,
        "decomposition": (
            "Sequence for ball or equal-radius octahedron. Both modes for box or cuboid. "
            "Use zero anchor shift. Even cuboids use separable. A ball sequence approximates "
            "the shape and ignores Strict radius."
        ),
        "input_mode": "Grayscale retains voxel intensities. Binary treats nonzero as foreground.",
        "mode": "Native scikit-image boundary handling for all passes.",
        "cval": "Outside sample for constant boundaries. Nonzero means foreground in binary mode.",
        "outside_selection": "Copy source values or write zero outside the output mask.",
    }
    input_help = {
        "image": "Scalar 3D SimpleITK image.",
        "mask": "Optional output selection. The operation uses neighborhoods across the full grid.",
    }
    output_help = {
        "image": "Processed volume. Binary mode outputs uint8 values of zero and 255.",
        "info": "Operation, footprint geometry, boundary mode, and voxel counts.",
    }
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _, shape, _ = centered_volume_footprint(p)
        volume_decomposition(p, shape)

    def process(self, inputs):
        p = self.parameters
        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        selected = _volume_selection(inputs.get("mask"), source, sitk)
        try:
            from skimage import morphology
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        footprint, shape, anchors = centered_volume_footprint(p, morphology)
        mode = volume_decomposition(p, shape)
        sequence = (
            native_footprint_sequence(morphology, p["footprint"], shape, mode)
            if mode != "none"
            else ()
        )
        operation = p["operation"]
        passes = 2 if operation in ("opening", "closing") else 1
        work = (
            sum(kernel.size * count for kernel, count in sequence) if sequence else footprint.size
        )
        if values.size * work * passes > _MAX_MORPHOLOGY_WORK:
            raise ValidationError("Reduce the volume or footprint to fit the morphology work limit")

        binary = p["input_mode"] == "binary"
        working = values != 0 if binary else values
        cval = _border_value(p, working.dtype)
        output = getattr(morphology, operation)(
            working, sequence or footprint, mode=p["mode"], cval=cval
        )
        if selected is not None:
            outside = ~selected
            output[outside] = working[outside] if p["outside_selection"] == "preserve" else 0
        if not np.isfinite(output).all():
            raise ValidationError(
                "Border mode produced nonfinite voxels. Use a finite border value"
            )
        changed = int(np.count_nonzero(output != working))
        if binary:
            output = output.astype(np.uint8) * 255
        native = sitk.GetImageFromArray(output, isVector=False)
        set_information(native, image_metadata(source))
        effective = (
            morphology.footprint_from_sequence(sequence)
            if p["footprint"] == "ball" and sequence
            else footprint
        )
        info = {
            "operation": operation,
            "footprint": p["footprint"],
            "decomposition": mode if sequence else "none",
            "input_mode": p["input_mode"],
            "mode": p["mode"],
            "cval": cval if p["mode"] == "constant" else None,
            "footprint_size_xyz": list(shape),
            "anchor_xyz": list(anchors),
            "active_footprint_cells": int(np.count_nonzero(effective)),
            "output_depth": output.dtype.name,
            "selected_voxels": values.size if selected is None else int(selected.sum()),
            "changed_voxels": changed,
        }
        if binary:
            info["foreground_voxels"] = int(np.count_nonzero(output))
        return Result(
            {"image": MedicalImage(native, self.input_payloads["image"]), "info": info},
            message=f"{operation.title()} · {changed:,} changed voxels",
        )


class VolumeSkeletonize(Block):
    type_id, title = "skimage.skeletonize_volume", "Skeletonize volume"
    category = block_type = "Image processing"
    subtype = "Morphology"
    description = "Thin foreground throughout a calibrated 3D volume using the Lee algorithm."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("mask", "sitk"), Port("voxel_count", "number"), Port("info", "data"))
    input_help = {
        "image": "Scalar 3D SimpleITK volume. Nonzero voxels are foreground.",
        "mask": "Optional same-grid mask. Excluded voxels become background before thinning.",
    }
    output_help = {
        "mask": "Binary skeleton on the source grid, with uint8 values of 0 and 255.",
        "voxel_count": "Number of foreground voxels in the skeleton.",
        "info": "Method, selected voxel count, and foreground counts before and after thinning.",
    }
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def process(self, inputs):
        try:
            from skimage.morphology import skeletonize
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc

        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        selected = _volume_selection(inputs.get("mask"), source, sitk)
        foreground = values != 0
        if selected is not None:
            foreground &= selected
        skeleton = skeletonize(foreground, method="lee")
        count = int(np.count_nonzero(skeleton))
        native = sitk.GetImageFromArray(skeleton.astype(np.uint8) * 255, isVector=False)
        set_information(native, image_metadata(source))
        info = {
            "method": "lee",
            "selected_voxels": values.size if selected is None else int(np.count_nonzero(selected)),
            "foreground_voxels": int(np.count_nonzero(foreground)),
            "skeleton_voxels": count,
        }
        return Result(
            {
                "mask": MedicalImage(native, self.input_payloads["image"]),
                "voxel_count": count,
                "info": info,
            },
            message=f"Lee · {count:,} skeleton voxels",
        )
