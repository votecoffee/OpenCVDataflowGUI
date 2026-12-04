"""Calibrated scalar 3D rank filters on the native uint8 and uint16 histograms."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .skimage_histogram_match import _volume_array, _volume_selection
from .skimage_regions import INSTALL
from .volume_footprints import (
    FOOTPRINT_CHOICES,
    FOOTPRINT_DEFAULTS,
    FOOTPRINT_HELP,
    FOOTPRINT_RANGES,
    centered_volume_footprint,
)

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


def _rank_footprint(p, morphology=None):
    # Centering lets the native backend use zero shifts. Its 3D shift_x
    # follows the first array axis (Z), while these settings use XYZ order.
    footprint, shape, anchors = centered_volume_footprint(p, morphology)
    active = int(np.count_nonzero(footprint))
    if p["operation"] == "noise_filter":
        center = tuple(size // 2 for size in footprint.shape)
        active -= int(footprint[center])
        if active == 0:
            raise ValidationError("Noise filtering needs an active neighbor beyond the anchor")
    return footprint, shape, anchors, active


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
    defaults = {**FOOTPRINT_DEFAULTS, "operation": "median"}
    parameter_choices = {**FOOTPRINT_CHOICES, "operation": _OPERATIONS}
    parameter_ranges = FOOTPRINT_RANGES
    parameter_help = {
        **FOOTPRINT_HELP,
        "operation": "Native rank operator. Pop counts contributing samples.",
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
        _rank_footprint(self.parameters if parameters is None else parameters)

    def process(self, inputs):
        p = self.parameters
        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        if values.dtype not in (np.uint8, np.uint16):
            raise ValidationError("Rank filtering requires a uint8 or uint16 scalar volume")
        neighbors = _volume_selection(inputs.get("mask"), source, sitk)
        selection = _volume_selection(inputs.get("output_mask"), source, sitk)
        try:
            from skimage import morphology
            from skimage.filters import rank
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        footprint, shape, anchors, active = _rank_footprint(p, morphology)
        bins = 256 if values.dtype == np.uint8 else max(3, int(values.max())) + 1
        work = values.size * (bins + footprint.size)
        if work > _MAX_HISTOGRAM_WORK:
            raise ValidationError("Volume, footprint and histogram bins exceed the rank work limit")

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
            "footprint": p["footprint"],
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
