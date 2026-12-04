"""Scikit-image Gaussian image sets with pixel-center provenance."""

import math

import numpy as np

from .core import Block, Port, Result
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import ImagePyramid, moved_payload
from .processing import image_value
from .skimage_regions import INSTALL

_ORDERS = ("nearest", "linear", "quadratic", "cubic", "quartic", "quintic")
_PADDING = {"edge": "nearest", "symmetric": "reflect"}
_CHANNELS = {"gray": (), "rgb": (3,), "bgr": (3,), "rgba": (4,), "bgra": (4,)}
_MAX_PIXELS = 8_388_608
_MAX_SAMPLES = 16_777_216
_MAX_FILTER_WORK = 1_000_000_000
_MAX_LEVELS = 9


def _level_sizes(shape, levels, downscale):
    sizes = [tuple(shape[1::-1])]
    for _ in range(1, levels or _MAX_LEVELS):
        current = sizes[-1]
        reduced = tuple(math.ceil(axis / downscale) for axis in current)
        if current == reduced:
            if levels:
                raise ValidationError("Requested more distinct pyramid levels than fit", "levels")
            break
        sizes.append(reduced)
    return sizes


def _gaussian_levels(image, sizes, p, sigma, settings):
    try:
        from skimage.transform import pyramid_gaussian, resize
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    mode = p["border"]
    channel = -1 if image.ndim == 3 else None
    if mode not in _PADDING:
        yield from pyramid_gaussian(
            image, max_layer=len(sizes) - 1, sigma=sigma, channel_axis=channel, **settings
        )
        return

    from skimage.filters import gaussian
    from skimage.util import img_as_float

    # These two modes need NumPy-to-SciPy aliases for the native smoothing step in 0.26.
    current = image
    if not settings["preserve_range"]:
        current = img_as_float(image)
    elif image.dtype.kind != "f":
        current = image.astype(np.float64)
    yield current
    for width, height in sizes[1:]:
        smoothed = gaussian(
            current,
            sigma=sigma,
            mode=_PADDING[mode],
            cval=settings["cval"],
            channel_axis=channel,
            preserve_range=True,
        )
        current = resize(
            smoothed,
            (height, width, *current.shape[2:]),
            order=settings["order"],
            mode=mode,
            cval=settings["cval"],
            anti_aliasing=False,
            preserve_range=True,
        )
        yield current


def _pixel_centers(largest, level_size):
    sx, sy = (base / level for base, level in zip(largest, level_size, strict=True))
    # ndimage.zoom(grid_mode=True) aligns outer pixel edges.
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


class SkimageGaussianPyramid(Block):
    type_id, title = "skimage.pyramid_gaussian", "Gaussian pyramid (scikit-image)"
    category = block_type = "Image processing"
    subtype = "Pyramids"
    description = "Build a Gaussian image set with configurable scale and level coordinates."
    inputs = (Port("image"),)
    outputs = (Port("images", "pyramid"), Port("image"), Port("info", "data"))
    defaults = {
        "levels": 4,
        "downscale": 2.0,
        "sigma_mode": "auto",
        "sigma": 1.0,
        "interpolation": "linear",
        "border": "reflect",
        "border_value": 0.0,
        "sample_mode": "preserve_dtype",
    }
    parameter_choices = {
        "sigma_mode": ("auto", "manual"),
        "interpolation": _ORDERS,
        "border": ("reflect", "constant", "edge", "symmetric", "wrap"),
        "sample_mode": ("preserve_dtype", "float_raw", "float_scaled"),
    }
    parameter_ranges = {
        "levels": NumericRange(0, _MAX_LEVELS, whole=True),
        "downscale": NumericRange(1, 32),
        "sigma": NumericRange(0, 64),
        "border_value": NumericRange(),
    }
    parameter_help = {
        "levels": "Total images including level zero. Zero builds up to nine distinct levels.",
        "downscale": "Reduce each spatial axis by this factor and round its size up.",
        "sigma_mode": "Auto uses one third of the downscale factor as the Gaussian sigma.",
        "sigma": "Manual Gaussian standard deviation in parent pixels per step. Zero skips blur.",
        "interpolation": "Native spline order zero through five after Gaussian smoothing.",
        "border": "Padding for smoothing and resizing.",
        "border_value": "Constant fill in the working sample units.",
        "sample_mode": "Keep source dtype, retain raw floating samples, or scale integer inputs "
        "to native float units.",
    }
    input_help = {
        "image": "Finite gray, RGB, BGR, RGBA or BGRA image. Smooths each stored channel.",
    }
    output_help = {
        "images": "Largest-first typed image set. Each level has a transform to level zero.",
        "image": "Level zero in the selected output dtype and sample units.",
        "info": "Level sizes and pixel-center transforms to level zero.",
    }
    payload_reference = "image"
    flow_primary = ("images",)
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if float(p["downscale"]) <= 1:
            raise ValidationError("Downscale must exceed one", "downscale")

    def process(self, inputs):
        source, p = inputs["image"], self.parameters
        image = image_value(source, require_finite=False)
        if not image.size or math.prod(image.shape[:2]) > _MAX_PIXELS:
            raise ValidationError("Gaussian pyramid base must have 1 to 8,388,608 pixels")
        encoding = image_format(source)
        if _CHANNELS.get(encoding) != image.shape[2:]:
            raise ValidationError("Use gray, RGB, BGR, RGBA or BGRA for Gaussian pyramids")
        downscale = float(p["downscale"])
        sizes = _level_sizes(image.shape, int(p["levels"]), downscale)
        channels = image.shape[2] if image.ndim == 3 else 1
        counts = [math.prod(size) * channels for size in sizes]
        if sum(counts) > _MAX_SAMPLES:
            raise ValidationError("Gaussian pyramid exceeds 16,777,216 samples across levels")
        sigma = downscale / 3 if p["sigma_mode"] == "auto" else float(p["sigma"])
        if 2 * sum(counts[:-1]) * (2 * math.ceil(4 * sigma) + 1) > _MAX_FILTER_WORK:
            raise ValidationError("Gaussian smoothing work limit exceeded. Reduce sigma or levels.")
        if not np.isfinite(image).all():
            raise ValidationError("Gaussian pyramid requires finite source samples")
        mode = p["sample_mode"]
        settings = {
            "downscale": downscale,
            "order": _ORDERS.index(p["interpolation"]),
            "mode": p["border"],
            "cval": float(p["border_value"]) if p["border"] == "constant" else 0.0,
            "preserve_range": mode != "float_scaled",
        }
        source_context = self.input_payloads["image"].copy()
        # A new Gaussian set has independent level provenance, even when built on a signed band.
        source_context.pop("laplacian_pyramid", None)
        source_context.pop("pyramid", None)
        largest = sizes[0]
        layers = _gaussian_levels(image, sizes, p, sigma, settings)
        levels, info = [], []
        for index, (level, size) in enumerate(zip(layers, sizes, strict=True)):
            if level.shape[1::-1] != size or not np.isfinite(level).all():
                raise ValidationError("Native pyramid returned an unexpected grid or samples")
            if mode == "preserve_dtype" and image.dtype.kind in "iu":
                limits = np.iinfo(image.dtype)
                level = np.rint(level).clip(limits.min, limits.max).astype(image.dtype)
            transform = _pixel_centers(largest, size)
            payload = moved_payload(source_context, transform, list(size))
            payload["pyramid"] = {
                "set_id": self.id,
                "level": index,
                "largest_size": list(largest),
                "to_largest": transform.tolist(),
                "level_count": len(sizes),
                "representation": "gaussian",
                "backend": "skimage",
            }
            levels.append(ImageArray(level, encoding, payload))
            info.append({"level": index, "size": list(size), "to_largest": transform.tolist()})
        images = ImagePyramid(tuple(levels))
        return Result(
            {"images": images, "image": images.largest, "info": info},
            message=f"{len(levels)} Gaussian levels · source {largest[0]} × {largest[1]}",
        )
