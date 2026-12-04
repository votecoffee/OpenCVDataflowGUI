"""Corner response maps and mask- or label-aware local peak selection."""

from math import inf
from numbers import Real

import numpy as np
from scipy import ndimage

from .active_contours import _color_samples, _image_samples, _luminance
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_circle
from .images import ImageArray
from .label_measurement import check_label_plane
from .parameter_validation import NumericRange, ValidationError
from .payloads import require_same_frame
from .processing import image_value
from .result_graphics import ACCEPTED
from .selection import SELECTION_INPUTS, RegionalOperation, selection_mask
from .skimage_regions import INSTALL

_DISTANCE_NORMS = {"chessboard": inf, "euclidean": 2, "manhattan": 1}
_BORDERS = ("constant", "reflect", "nearest", "mirror", "wrap")
_BORDER_PIXELS = NumericRange(0, 8192, whole=True)


def _feature_module():
    try:
        from skimage import feature
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return feature


def _footprint(p):
    if p["footprint"] == "square":
        return None
    if p["footprint"] == "disk":
        radius = int(p["footprint_radius"])
        y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        return x**2 + y**2 <= radius**2
    rows = p["custom_footprint"]
    if (
        not isinstance(rows, list)
        or len(rows) not in range(1, 32, 2)
        or not all(isinstance(row, list) and len(row) == len(rows[0]) for row in rows)
        or len(rows[0]) not in range(1, 32, 2)
    ):
        raise ValidationError(
            "Enter an odd rectangular footprint up to 31 × 31", "custom_footprint"
        )
    if any(not isinstance(value, Real) or value not in (0, 1) for row in rows for value in row):
        raise ValidationError("Footprint cells must be 0 or 1", "custom_footprint")
    footprint = np.asarray(rows, dtype=bool)
    if not footprint[footprint.shape[0] // 2, footprint.shape[1] // 2]:
        raise ValidationError("The footprint center must be 1", "custom_footprint")
    return footprint


def _excluded_border(p):
    mode = p["border_mode"]
    if mode == "per_axis":
        axes = p["border_axes"]
        if not isinstance(axes, list) or len(axes) != 2:
            raise ValidationError("Enter border margins as [X, Y]", "border_axes")
        x, y = (_BORDER_PIXELS.check(value, "Border margin", "border_axes") for value in axes)
        return y, x
    return {"include": False, "distance": True, "fixed": int(p["border_pixels"])}[mode]


def _peak_labels(inputs, source, mask):
    labels = inputs.get("labels")
    if labels is None:
        return (None if mask is None else (mask != 0).astype(np.int32)), None
    check_label_plane(labels)
    if labels.shape != source.shape:
        raise ValidationError("Peak labels must have the same dimensions as the response")
    require_same_frame((source, labels), message="Peak labels must share the response image grid")
    active = labels > 0
    if mask is not None:
        active &= mask != 0
    ids, compact = np.unique(labels[active], return_inverse=True)
    if len(ids) > 1024:
        raise ValidationError("Select up to 1024 labeled regions for peak detection")
    dense = np.zeros(labels.shape, dtype=np.int32)
    dense[active] = compact + 1
    boxes = ndimage.find_objects(dense)
    if sum((y.stop - y.start) * (x.stop - x.start) for y, x in boxes) > 12_000_000:
        raise ValidationError("Use smaller label extents for peak detection")
    return dense, labels


class LocalPeaks(Block):
    type_id, title = "skimage.peak_local_max", "Find local peaks"
    category = block_type = "Inspection"
    subtype = "Features"
    inputs = (*SELECTION_INPUTS, Port("labels", required=False, required_when_connected=True))
    outputs = (
        Port("points", "data"),
        Port("peaks", "data"),
        Port("mask", visual_type="mask"),
        Port("count", "number"),
    )
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = preview_safe = True
    defaults = {
        "min_distance": 3,
        "distance_norm": "chessboard",
        "p_norm": 2.0,
        "footprint": "square",
        "footprint_radius": 3,
        "custom_footprint": [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
        "use_absolute_threshold": False,
        "threshold_abs": 0.0,
        "use_relative_threshold": False,
        "threshold_rel": 0.0,
        "border_mode": "distance",
        "border_pixels": 0,
        "border_axes": [0, 0],
        "maximum_peaks": 256,
        "peaks_per_label": 0,
    }
    parameter_choices = {
        "distance_norm": (*_DISTANCE_NORMS, "custom"),
        "footprint": ("square", "disk", "custom"),
        "border_mode": ("distance", "include", "fixed", "per_axis"),
    }
    parameter_ranges = {
        "min_distance": NumericRange(1, 128, whole=True),
        "p_norm": NumericRange(1, 32),
        "footprint_radius": NumericRange(1, 31, whole=True),
        "threshold_abs": NumericRange(),
        "threshold_rel": NumericRange(0, 1),
        "border_pixels": _BORDER_PIXELS,
        "maximum_peaks": NumericRange(1, 4096, whole=True),
        "peaks_per_label": NumericRange(0, 4096, whole=True),
    }
    parameter_help = {
        "min_distance": "Minimum native spacing between selected peaks, in pixels.",
        "p_norm": "Minkowski distance exponent in Custom distance mode.",
        "footprint": "Square uses Minimum distance as its radius. Disk or custom overrides this.",
        "threshold_abs": "Native absolute cutoff in response units, when enabled.",
        "threshold_rel": "Native fraction of maximum response, when enabled.",
        "border_mode": "Exclude Minimum distance, include the boundary, or use fixed margins.",
        "border_axes": "Excluded columns and rows [X, Y] in Per axis mode.",
        "maximum_peaks": "Maximum number of selected peaks over the full image.",
        "peaks_per_label": "Maximum on each label when labels are used. Zero has no per-label cap.",
    }
    input_help = {
        "image": "Finite monochrome response or intensity image. Scores retain its numeric units.",
        "mask": "Restrict peak search to the selected pixels.",
        "region": "Restrict peak search to the region and any wired mask.",
        "labels": "Optional aligned integer label image. Search each positive ID separately.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _footprint(p)
        _excluded_border(p)

    def process(self, inputs):
        source = inputs["image"]
        values = image_value(source)
        if values.ndim != 2 or not 0 < values.size <= 2_100_000 or max(values.shape) > 8192:
            raise ValidationError("Use a nonempty 2D response up to 2.1 million pixels")
        p = self.parameters
        labels, original = _peak_labels(inputs, source, selection_mask(inputs, source))
        norm = _DISTANCE_NORMS.get(p["distance_norm"], float(p["p_norm"]))
        per_label = (int(p["peaks_per_label"]) or inf) if original is not None else inf
        if labels is None or np.any(labels):
            coordinates = _feature_module().peak_local_max(
                values,
                min_distance=int(p["min_distance"]),
                threshold_abs=float(p["threshold_abs"]) if p["use_absolute_threshold"] else None,
                threshold_rel=float(p["threshold_rel"]) if p["use_relative_threshold"] else None,
                exclude_border=_excluded_border(p),
                num_peaks=int(p["maximum_peaks"]),
                footprint=_footprint(p),
                labels=labels,
                num_peaks_per_label=per_label,
                p_norm=norm,
            )
        else:
            coordinates = np.empty((0, 2), dtype=np.intp)
        ordered = sorted(coordinates.tolist(), key=lambda yx: (-float(values[*yx]), *yx))
        peak_mask = np.zeros(values.shape, dtype=np.uint8)
        points, rows = [], []
        for y, x in ordered:
            points.append([x, y])
            row = {"point": [x, y], "score": float(values[y, x])}
            if original is not None:
                row["label"] = int(original[y, x])
            rows.append(row)
            peak_mask[y, x] = 255
        drawings = {}
        if self.generate_graphics and points:
            drawings["local peaks"] = GraphicDrawing(
                tuple(graphic_circle(x, y, 3, ACCEPTED) for x, y in points)
            )
        return Result(
            {"points": points, "peaks": rows, "mask": peak_mask, "count": len(points)},
            drawings=drawings,
            message=f"{len(points)} local peaks",
        )


class _CornerMap(RegionalOperation, Block):
    category = block_type = "Inspection"
    subtype = "Features"
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = preview_safe = True
    region_background = "zero"
    input_help = {
        "image": "Finite grayscale or RGB/BGR(A) intensities. Color is converted to luminance.",
        "mask": "Zero outputs outside the mask while keeping full-image neighborhoods.",
        "region": "Zero outputs outside the region and any wired mask.",
    }

    @staticmethod
    def _gray(source):
        values = _color_samples(source, _image_samples(source))
        return _luminance(source, values).astype(np.float64, copy=False)


class FoerstnerCorner(_CornerMap):
    type_id, title = "skimage.corner_foerstner", "Förstner corner response"
    outputs = (Port("weight"), Port("roundness"), Port("candidates", visual_type="mask"))
    region_outputs = ("weight", "roundness", "candidates")
    defaults = {"sigma": 1.0, "minimum_roundness": 0.5}
    parameter_ranges = {"sigma": NumericRange(0.1, 32), "minimum_roundness": NumericRange(0, 1)}
    parameter_help = {
        "sigma": "Gaussian integration scale for the structure tensor, in pixels.",
        "minimum_roundness": "Candidate mask requires this roundness and a positive weight.",
    }

    def process(self, inputs):
        p = self.parameters
        weight, roundness = _feature_module().corner_foerstner(
            self._gray(inputs["image"]), sigma=float(p["sigma"])
        )
        candidates = ((weight > 0) & (roundness >= float(p["minimum_roundness"]))).astype(np.uint8)
        return Result(
            {
                "weight": ImageArray(weight, "gray"),
                "roundness": ImageArray(roundness, "gray"),
                "candidates": candidates * 255,
            }
        )


class KitchenRosenfeldCorner(_CornerMap):
    type_id, title = "skimage.corner_kitchen_rosenfeld", "Kitchen–Rosenfeld corner response"
    outputs = (Port("response"),)
    region_outputs = ("response",)
    defaults = {"border": "constant", "border_value": 0.0}
    parameter_choices = {"border": _BORDERS}
    parameter_ranges = {"border_value": NumericRange(-1e12, 1e12)}
    parameter_help = {
        "border": "Boundary extension for the first and second derivatives.",
        "border_value": "Exterior intensity when the border is Constant.",
    }

    def process(self, inputs):
        p = self.parameters
        response = _feature_module().corner_kitchen_rosenfeld(
            self._gray(inputs["image"]), mode=p["border"], cval=float(p["border_value"])
        )
        return Result({"response": ImageArray(response, "gray")})
