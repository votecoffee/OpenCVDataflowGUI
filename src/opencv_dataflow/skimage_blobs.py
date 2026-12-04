"""Native scale-space blob detection for 2D images and scalar volumes."""

from math import sqrt

import numpy as np

from .active_contours import _color_samples, _image_samples, _luminance
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_circle, graphic_object
from .objects import circle_item, collection, ellipse_item
from .parameter_validation import NumericRange, ValidationError
from .result_graphics import ACCEPTED
from .selection import SELECTION_INPUTS, selection_mask
from .simpleitk_image import geometry, require_medical, same_geometry, sitk_module
from .skimage_regions import INSTALL

_SIGMA = NumericRange(0.5, 64)
_BORDER = NumericRange(0, 8192, whole=True)
_AXIS_DEFAULTS = {"sigma_mode": "isotropic", "min_sigma_axes": [1, 1], "max_sigma_axes": [20, 20]}
_AXIS_CHOICES = {"sigma_mode": ("isotropic", "per_axis")}
_AXIS_HELP = {
    "sigma_mode": "Use one standard deviation or independent bounds in X, Y or X, Y, Z order.",
    "min_sigma_axes": "Lower per-axis sigma limits in pixels or voxels in Per axis mode.",
    "max_sigma_axes": "Upper per-axis sigma limits in pixels or voxels in Per axis mode.",
    "polarity": "Choose bright features, or flip the sign before searching for dark ones.",
    "exclude_border": "Ignore this many edge samples on each axis when the axis list is empty.",
    "exclude_border_axes": "Optional edge margins in X, Y or X, Y, Z order.",
}
_LINEAR_DEFAULTS = {"num_sigma": 10, "log_scale": False}


def _axis_values(values, dimensions, numeric_range, name):
    if not isinstance(values, list) or len(values) != dimensions:
        raise ValidationError(f"Enter {dimensions} values in X, Y or X, Y, Z order", name)
    return tuple(
        numeric_range.check(value, name.replace("_", " ").capitalize(), name)
        for value in reversed(values)
    )


def _settings(p, operation, dimensions):
    if p.get("sigma_mode") == "per_axis":
        low = _axis_values(p["min_sigma_axes"], dimensions, _SIGMA, "min_sigma_axes")
        high = _axis_values(p["max_sigma_axes"], dimensions, _SIGMA, "max_sigma_axes")
    else:
        low, high = float(p["min_sigma"]), float(p["max_sigma"])
    if np.any(np.asarray(low) > np.asarray(high)):
        fields = (
            ("min_sigma", "max_sigma") if np.isscalar(low) else ("min_sigma_axes", "max_sigma_axes")
        )
        raise ValidationError("Maximum sigma must be at least minimum sigma on every axis", *fields)
    options = {
        "min_sigma": low,
        "max_sigma": high,
        "threshold": float(p["threshold"]),
        "threshold_rel": float(p["threshold_rel"]) or None,
        "overlap": float(p["overlap"]),
    }
    if operation == "blob_dog":
        ratio = float(p["sigma_ratio"])
        scales = int(np.mean(np.log(np.asarray(high) / low) / np.log(ratio) + 1))
        if scales > 32:
            raise ValidationError(
                "Increase sigma ratio or narrow the bounds to 32 scales", "sigma_ratio"
            )
        options["sigma_ratio"] = ratio
    else:
        scales = int(p["num_sigma"])
        options.update(num_sigma=scales, log_scale=p["log_scale"])
    if operation != "blob_doh":
        border = p["exclude_border_axes"]
        options["exclude_border"] = (
            _axis_values(border, dimensions, _BORDER, "exclude_border_axes")
            if border != []
            else _BORDER.check(p["exclude_border"], "Exclude border", "exclude_border")
        )
    return options, scales


def _scalar_volume(value):
    native = require_medical(value)
    if (
        native.GetDimension() != 3
        or native.GetNumberOfComponentsPerPixel() != 1
        or "vector" in native.GetPixelIDTypeAsString().lower()
    ):
        raise ValidationError("Blob detection requires a scalar 3D volume")
    return native


def _float_samples(values):
    try:
        from skimage.util import img_as_float64
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return img_as_float64(values)


class _ScaleBlob(Block):
    operation: str
    dimensions = 2
    category = block_type = "Inspection"
    subtype = "Features"
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    defaults = {
        "min_sigma": 1.0,
        "max_sigma": 30.0,
        "threshold": 0.2,
        "threshold_rel": 0.0,
        "overlap": 0.5,
        "minimum_count": 0,
    }
    parameter_ranges = {
        "min_sigma": _SIGMA,
        "max_sigma": _SIGMA,
        "threshold": NumericRange(0, 1e12),
        "threshold_rel": NumericRange(0, 1),
        "overlap": NumericRange(0, 1),
        "minimum_count": NumericRange(0, 2048, whole=True),
    }
    parameter_help = {
        "min_sigma": "Lower filter scale in pixels or voxels.",
        "max_sigma": "Upper filter scale in pixels or voxels.",
        "threshold": "Minimum native response. Integer input is converted to floating-point units.",
        "threshold_rel": "Fraction of the maximum native response. Zero disables this gate.",
        "overlap": "Allowed overlap before the native detector removes one candidate.",
        "num_sigma": "Number of sampled scales.",
        "log_scale": "Space the scales logarithmically.",
        "sigma_ratio": "Multiplier between successive Gaussian scales.",
        "minimum_count": "Require at least this many selected blobs. Zero disables the check.",
    }

    def _operation(self, parameters):
        return self.operation

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _settings(p, self._operation(p), self.dimensions)

    def _detect(self, values, mask):
        try:
            from skimage import feature
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        p = self.parameters
        operation = self._operation(p)
        options, scales = _settings(p, operation, self.dimensions)
        if values.size * scales > 8_000_000:
            raise ValidationError("The scale-space grid can have up to 8 million samples")
        if p.get("polarity") == "dark":
            values = -values
        detected = getattr(feature, operation)(values, **options)
        if mask is not None and len(detected):
            detected = detected[mask[tuple(detected[:, : self.dimensions].astype(int).T)] != 0]
        if len(detected) > 2048:
            raise ValidationError(
                "More than 2048 blobs. Increase the threshold or narrow the selection"
            )
        return sorted(detected, key=tuple)

    def _result(self, outputs, count):
        passed = count >= self.parameters["minimum_count"]
        return Result(
            outputs,
            passed=passed,
            message=f"{count} blob centers",
            fail_reasons=[] if passed else ["scale_blob_count_below_minimum"],
        )


class _ImageScaleBlob(_ScaleBlob):
    inputs = SELECTION_INPUTS
    outputs = (Port("collection", "data"), Port("points", "data"), Port("count", "number"))
    input_help = {
        "image": "Grayscale or RGB/BGR(A). Color uses luminance. Centers are in image indices.",
        "mask": "Keep centers inside the mask after full-image detection and overlap suppression.",
        "region": "Keep centers inside the region and any wired mask.",
    }

    def process(self, inputs):
        source = inputs["image"]
        samples = _image_samples(source)
        values = _luminance(source, _float_samples(_color_samples(source, samples)))
        selected = self._detect(values, selection_mask(inputs, source))
        elliptical = self.parameters.get("sigma_mode") == "per_axis"
        items, points = [], []
        for index, row in enumerate(selected, 1):
            y, x, *sigma = map(float, row)
            points.append([x, y])
            if elliptical:
                ry, rx = np.asarray(sigma) * sqrt(2)
                major, minor = sorted((rx, ry), reverse=True)
                item = ellipse_item(
                    {
                        "center": [x, y],
                        "axis_lengths": [2 * major, 2 * minor],
                        "angle_degrees": 0.0 if rx >= ry else 90.0,
                    },
                    index,
                )
                item["metrics"].update(sigma_x=sigma[1], sigma_y=sigma[0])
            else:
                radius = sigma[0] * (1 if self.operation == "blob_doh" else sqrt(2))
                item = circle_item((x, y, radius), None, index)
                item["metrics"]["sigma"] = sigma[0]
            items.append(item)
        result = self._result(
            {
                "collection": collection(
                    "ellipses" if elliptical else "circles",
                    items,
                    source,
                    self.input_payloads["image"],
                ),
                "points": points,
                "count": len(items),
            },
            len(items),
        )
        if self.generate_graphics and items:
            if elliptical:
                objects = (
                    graphic_object("polyline", item["geometry"]["points"], ACCEPTED, closed=True)
                    for item in items
                )
            else:
                objects = (
                    graphic_circle(
                        *item["geometry"]["center"], item["geometry"]["radius"], ACCEPTED
                    )
                    for item in items
                )
            result.drawings["blob scale estimates"] = GraphicDrawing(tuple(objects))
        return result


class BlobLoG(_ImageScaleBlob):
    type_id, title, operation = "skimage.blob_log", "Laplacian of Gaussian blobs", "blob_log"
    defaults = {
        **_ScaleBlob.defaults,
        **_AXIS_DEFAULTS,
        **_LINEAR_DEFAULTS,
        "polarity": "bright",
        "exclude_border": 0,
        "exclude_border_axes": [],
    }
    parameter_choices = {**_AXIS_CHOICES, "polarity": ("bright", "dark")}
    parameter_ranges = {**_ScaleBlob.parameter_ranges, "num_sigma": NumericRange(1, 32, whole=True)}
    parameter_help = {**_ScaleBlob.parameter_help, **_AXIS_HELP}


class BlobDoG(_ImageScaleBlob):
    type_id, title, operation = "skimage.blob_dog", "Difference of Gaussians blobs", "blob_dog"
    defaults = {
        **_ScaleBlob.defaults,
        **_AXIS_DEFAULTS,
        "threshold": 0.5,
        "sigma_ratio": 1.6,
        "polarity": "bright",
        "exclude_border": 0,
        "exclude_border_axes": [],
    }
    parameter_choices = BlobLoG.parameter_choices
    parameter_ranges = {**_ScaleBlob.parameter_ranges, "sigma_ratio": NumericRange(1.05, 4)}
    parameter_help = BlobLoG.parameter_help


class BlobDoH(_ImageScaleBlob):
    type_id, title, operation = "skimage.blob_doh", "Determinant of Hessian blobs", "blob_doh"
    defaults = {**_ScaleBlob.defaults, **_LINEAR_DEFAULTS, "min_sigma": 3.0, "threshold": 0.01}
    parameter_ranges = {**BlobLoG.parameter_ranges, "min_sigma": NumericRange(3, 64)}
    parameter_help = {
        **_ScaleBlob.parameter_help,
        "min_sigma": "The box-filter approximation starts at 3 pixels. Both polarities respond.",
    }


class VolumeBlobs(_ScaleBlob):
    type_id, title = "skimage.volume_blobs", "Scale-space volume blobs"
    dimensions = 3
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("blobs", "data"), Port("count", "number"))
    defaults = {
        **BlobLoG.defaults,
        "method": "blob_log",
        "sigma_ratio": 1.6,
        "min_sigma_axes": [1, 1, 1],
        "max_sigma_axes": [20, 20, 20],
    }
    parameter_choices = {**BlobLoG.parameter_choices, "method": ("blob_log", "blob_dog")}
    parameter_ranges = {**BlobLoG.parameter_ranges, "sigma_ratio": NumericRange(1.05, 4)}
    parameter_help = BlobLoG.parameter_help
    input_help = {
        "image": "Scalar SimpleITK volume. Scale bounds are in voxel units.",
        "mask": "Optional nonzero inclusion mask on the same physical grid.",
    }

    def _operation(self, parameters):
        return parameters["method"]

    def process(self, inputs):
        source = _scalar_volume(inputs["image"])
        if np.prod(source.GetSize(), dtype=np.int64) > 2_100_000:
            raise ValidationError("Volume blob detection supports up to 2.1 million voxels")
        sitk = sitk_module()
        mask = None
        if "mask" in inputs:
            selection = _scalar_volume(inputs["mask"])
            if not same_geometry(source, selection):
                raise ValidationError("Blob volume mask must share the image physical grid")
            mask = sitk.GetArrayViewFromImage(selection)
            if not np.isfinite(mask).all():
                raise ValidationError("Blob volume mask must be finite")
        values = _float_samples(sitk.GetArrayViewFromImage(source))
        if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e12:
            raise ValidationError("Volume blob intensities must be finite and within ±1e12")
        items = []
        spacing = source.GetSpacing()
        for row in self._detect(values, mask):
            z, y, x, *sigma = map(float, row)
            center = (x, y, z)
            sigmas = list(reversed(sigma)) if len(sigma) == 3 else sigma * 3
            radii = [scale * sqrt(3) for scale in sigmas]
            items.append(
                {
                    "center_xyz": list(center),
                    "physical_center": list(source.TransformContinuousIndexToPhysicalPoint(center)),
                    "sigma_xyz": sigmas,
                    "radius_xyz": radii,
                    "physical_radius_xyz": [
                        radius * step for radius, step in zip(radii, spacing, strict=True)
                    ],
                }
            )
        return self._result(
            {
                "blobs": {"grid": geometry(source), "items": items, "count": len(items)},
                "count": len(items),
            },
            len(items),
        )
