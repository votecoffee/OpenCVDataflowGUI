"""Mahotas Zernike moments and threshold adjacency descriptors."""

from math import ceil, prod

import cv2
import numpy as np

from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_box, graphic_circle
from .parameter_validation import NumericRange, ValidationError
from .processing import gray_image
from .selection import selection_mask
from .simpleitk_image import geometry, require_medical, same_geometry, sitk_module

_INTEGER_DEPTHS = (np.uint8, np.uint16)
_MAX_SAMPLES = 2_100_000
_MAX_ZERNIKE_TERMS = 4_000_000
_COLOR = (60, 210, 250)
_IMAGE_INPUTS = (
    Port("image"),
    Port("mask", required=False, required_when_connected=True),
    Port("region", "data", required=False, required_when_connected=True),
)


def _backend():
    try:
        import mahotas
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            'Install the Mahotas extra with python -m pip install ".[mahotas]"'
        ) from exc
    return mahotas


def _check_size(shape):
    if not 0 < prod(shape) <= _MAX_SAMPLES:
        raise ValidationError("Mahotas descriptors need between 1 and 2.1 million samples")


class _MahotasDescriptor(Block):
    category, block_type, subtype = "Inspection", "Inspection", "Texture"
    outputs = (Port("vector", "data"), Port("report", "data"))
    output_help = {
        "vector": "Ordered numeric descriptor for comparison, classification, or vector search.",
        "report": "Names in vector order, actual measurement settings, and Mahotas version.",
    }
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = True

    @staticmethod
    def descriptor_result(values, names, backend, report, drawings=None):
        values = np.asarray(values)
        if values.shape != (len(names),) or not np.isfinite(values).all():
            raise ValidationError("Mahotas returned an invalid descriptor")
        return Result(
            {
                "vector": values.tolist(),
                "report": {
                    **report,
                    "backend": "mahotas",
                    "backend_version": backend.__version__,
                    "feature_names": names,
                },
            },
            message=f"{len(names)} descriptor values",
            drawings=drawings or {},
        )


class ZernikeMoments(_MahotasDescriptor):
    type_id, title = "mahotas.zernike_moments", "Zernike shape moments"
    subtype = "Shape descriptors"
    description = "Measure rotation-invariant moment magnitudes on a selected pixel disk."
    inputs = _IMAGE_INPUTS
    defaults = {
        "weighting": "binary",
        "minimum_intensity": 0.0,
        "degree": 8,
        "center_mode": "center_of_mass",
        "center_x": 0.0,
        "center_y": 0.0,
        "radius_mode": "fit_foreground",
        "radius": 64,
    }
    parameter_choices = {
        "weighting": ("binary", "intensity"),
        "center_mode": ("center_of_mass", "manual"),
        "radius_mode": ("fit_foreground", "manual"),
    }
    parameter_ranges = {
        "minimum_intensity": NumericRange(0, 1e38),
        "degree": NumericRange(0, 16, whole=True),
        "center_x": NumericRange(-1_000_000, 1_000_000),
        "center_y": NumericRange(-1_000_000, 1_000_000),
        "radius": NumericRange(1, 1_000_000, whole=True),
    }
    parameter_help = {
        "weighting": "Give each foreground pixel equal mass or weight it by brightness.",
        "minimum_intensity": "Foreground intensities must exceed this threshold in source units.",
        "degree": "Maximum polynomial degree. Keep it fixed when comparing vectors.",
        "center_mode": "Use selected foreground mass or an explicit center in source pixels.",
        "center_x": "Manual horizontal center in source pixels.",
        "center_y": "Manual vertical center in source pixels.",
        "radius_mode": "Fit a disk to the selected foreground or use a fixed radius.",
        "radius": "Manual disk radius in source pixels. Foreground outside the disk is ignored.",
    }
    input_help = {
        "image": "Grayscale or color uint8, uint16, or float32. Color is converted to grayscale.",
        "mask": "Select foreground from the nonzero mask pixels.",
        "region": "Intersect a rectangle, circle, or polygon with any wired mask.",
    }

    def process(self, inputs):
        source, p = inputs["image"], self.parameters
        _check_size(source.shape[:2])
        gray = gray_image(source, (*_INTEGER_DEPTHS, np.float32))
        mask = selection_mask(inputs, source)
        foreground = gray > p["minimum_intensity"]
        if mask is not None:
            foreground &= mask != 0
        left, top, width, height = cv2.boundingRect(foreground.astype(np.uint8))
        if not width:
            raise ValidationError("Zernike moments need positive foreground inside the selection")
        rows, columns = slice(top, top + height), slice(left, left + width)
        foreground = foreground[rows, columns]
        weights = foreground if p["weighting"] == "binary" else np.where(
            foreground, gray[rows, columns], 0
        )
        backend = _backend()
        if p["center_mode"] == "center_of_mass":
            cy, cx = map(float, backend.center_of_mass(weights))
        else:
            cy, cx = float(p["center_y"]) - top, float(p["center_x"]) - left
        y, x = np.nonzero(foreground)
        dy, dx = y - cy, x - cx
        radius = (
            max(1, ceil(np.hypot(dy, dx).max()))
            if p["radius_mode"] == "fit_foreground"
            else int(p["radius"])
        )
        distance = np.sqrt((dx / radius)**2 + (dy / radius)**2)
        support = int(np.count_nonzero(distance <= 1))
        if not support:
            raise ValidationError("The Zernike disk contains no foreground", "radius")
        degree = int(p["degree"])
        if support * (degree + 2) > _MAX_ZERNIKE_TERMS:
            raise ValidationError("Reduce the Zernike degree or select a smaller disk", "degree")

        values = backend.features.zernike_moments(weights, radius, degree=degree, cm=(cy, cx))
        names = [f"zernike_n{n}_m{m}" for n in range(degree + 1) for m in range(n % 2, n + 1, 2)]
        x, y = cx + left, cy + top
        drawings = {}
        if self.generate_graphics:
            drawings["Zernike disk"] = GraphicDrawing(
                (graphic_circle(x, y, radius, _COLOR, thickness=2), graphic_circle(x, y, 2, _COLOR))
            )
        return self.descriptor_result(
            values, names, backend,
            {
                "model": "mahotas_zernike_v1",
                "center_xy": [x, y],
                "radius_pixels": radius,
                "degree": degree,
                "weighting": p["weighting"],
                "minimum_intensity": float(p["minimum_intensity"]),
                "foreground_count": int(np.count_nonzero(foreground)),
                "disk_sample_count": support,
            },
            drawings,
        )


def _selected_box(shape, mask):
    if mask is None:
        return tuple(slice(0, length) for length in shape)
    box = []
    for axis in range(mask.ndim):
        other_axes = tuple(index for index in range(mask.ndim) if index != axis)
        occupied = np.flatnonzero(np.any(mask, axis=other_axes))
        if not occupied.size:
            raise ValidationError("PFTAS needs a nonempty selection")
        box.append(slice(int(occupied[0]), int(occupied[-1]) + 1))
    box = tuple(box)
    if not mask[box].all():
        raise ValidationError("PFTAS selection must fill a rectangle or cuboid")
    return box


class _ThresholdAdjacency(_MahotasDescriptor):
    defaults = {"threshold_mode": "otsu", "threshold": 128}
    parameter_choices = {"threshold_mode": ("otsu", "fixed")}
    parameter_ranges = {"threshold": NumericRange(0, 65535, whole=True)}
    parameter_help = {
        "threshold_mode": "Use the native Otsu threshold or enter a fixed threshold.",
        "threshold": "Fixed cut in source intensity units, bounded by the input bit depth.",
    }

    def measure(self, values, box, *, grid=None):
        depth = int(np.iinfo(values.dtype).max)
        backend = _backend()
        mode = self.parameters["threshold_mode"]
        threshold = (
            int(backend.otsu(values)) if mode == "otsu" else int(self.parameters["threshold"])
        )
        if threshold > depth:
            raise ValidationError(
                f"Threshold must be at most {depth} for {values.dtype}", "threshold"
            )
        descriptor = backend.features.pftas(values, T=threshold)
        names = [
            f"{polarity}_{group}_neighbors_{count}"
            for polarity in ("direct", "inverse")
            for group in ("mean_band", "above_lower_band", "above_mean")
            for count in range(3**values.ndim)
        ]
        origin = [axis.start for axis in reversed(box)]
        size = list(reversed(values.shape))
        drawings = {}
        if self.generate_graphics and values.ndim == 2:
            drawings["Texture window"] = GraphicDrawing((graphic_box(*origin, *size, _COLOR),))
        report = {
            "model": "mahotas_pftas_v1",
            "dimension": values.ndim,
            "dtype": str(values.dtype),
            "threshold_mode": mode,
            "threshold": threshold,
            "window_origin_xyz": origin,
            "window_size_xyz": size,
        }
        if grid is not None:
            report["source_geometry"] = grid
        return self.descriptor_result(descriptor, names, backend, report, drawings)


class ThresholdAdjacency(_ThresholdAdjacency):
    type_id, title = "mahotas.pftas", "Threshold adjacency texture (PFTAS)"
    description = "Describe 2D texture with six normalized neighbor-count histograms."
    inputs = _IMAGE_INPUTS
    input_help = {
        "image": "Grayscale or color uint8/uint16. Color is converted to grayscale.",
        "mask": "The selected pixels must fill an axis-aligned rectangle.",
        "region": "Intersection with any wired mask must fill an axis-aligned rectangle.",
    }

    def process(self, inputs):
        source = inputs["image"]
        _check_size(source.shape[:2])
        gray = gray_image(source, _INTEGER_DEPTHS)
        box = _selected_box(gray.shape, selection_mask(inputs, source))
        return self.measure(np.ascontiguousarray(gray[box]), box)


class VolumeThresholdAdjacency(_ThresholdAdjacency):
    type_id, title = "mahotas.pftas_volume", "Volume threshold adjacency texture (PFTAS)"
    description = "Describe 3D texture on a scalar SimpleITK voxel grid."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    input_help = {
        "image": "Scalar 3D SimpleITK volume in uint8 or uint16.",
        "mask": "Scalar volume on the same physical grid. Nonzero voxels must fill a cuboid.",
    }

    @staticmethod
    def _scalar_volume(value):
        native = require_medical(value)
        if (
            native.GetDimension() != 3
            or native.GetNumberOfComponentsPerPixel() != 1
            or "vector" in native.GetPixelIDTypeAsString().lower()
        ):
            raise ValidationError("PFTAS needs a scalar 3D SimpleITK volume")
        return native

    def process(self, inputs):
        sitk = sitk_module()
        image = self._scalar_volume(inputs["image"])
        _check_size(image.GetSize())
        values = sitk.GetArrayViewFromImage(image)
        if values.dtype not in _INTEGER_DEPTHS:
            raise ValidationError("PFTAS volume intensity depth must be uint8 or uint16")
        mask = None
        if "mask" in inputs:
            selection = self._scalar_volume(inputs["mask"])
            if not same_geometry(image, selection):
                raise ValidationError("PFTAS volume mask must share the source physical grid")
            mask = sitk.GetArrayViewFromImage(selection)
            if not np.isfinite(mask).all():
                raise ValidationError("PFTAS volume mask must be finite")
        box = _selected_box(values.shape, mask)
        return self.measure(np.ascontiguousarray(values[box]), box, grid=geometry(image))
