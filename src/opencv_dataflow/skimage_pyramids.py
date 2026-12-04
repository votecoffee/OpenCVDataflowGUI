"""Scikit-image Gaussian and Laplacian sets with pixel-center provenance."""

import math

import numpy as np

from .core import Block, Port, Result
from .images import ImageArray, image_format
from .laplacian_pyramids import SKIMAGE_SCALE_SPACE_MODEL, laplacian_preview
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


def _scale_space_levels(image, sizes, sigma, settings, detail):
    try:
        from skimage.transform import pyramid_gaussian, pyramid_laplacian, resize
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    mode = settings["mode"]
    channel = -1 if image.ndim == 3 else None
    if mode not in _PADDING:
        build = pyramid_laplacian if detail else pyramid_gaussian
        yield from build(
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
    for index in range(len(sizes)):
        final = index + 1 == len(sizes)
        if final and not detail:
            yield current
            break
        smoothed = gaussian(
            current,
            sigma=sigma,
            mode=_PADDING[mode],
            cval=settings["cval"],
            channel_axis=channel,
            preserve_range=True,
        )
        yield current - smoothed if detail else current
        if not final:
            width, height = sizes[index + 1]
            current = resize(
                smoothed,
                (height, width, *current.shape[2:]),
                order=settings["order"],
                mode=mode,
                cval=settings["cval"],
                anti_aliasing=False,
                preserve_range=True,
            )


def _pixel_centers(largest, level_size):
    sx, sy = (base / level for base, level in zip(largest, level_size, strict=True))
    # ndimage.zoom(grid_mode=True) aligns outer pixel edges.
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


class _SkimagePyramid(Block):
    category = block_type = "Image processing"
    subtype = "Pyramids"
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
    representation = "gaussian"

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if float(p["downscale"]) <= 1:
            raise ValidationError("Downscale must exceed one", "downscale")

    def process(self, inputs):
        source, p = inputs["image"], self.parameters
        detail = self.representation == "laplacian_scale_space"
        kind = "Laplacian" if detail else "Gaussian"
        image = image_value(source, require_finite=False)
        if not image.size or math.prod(image.shape[:2]) > _MAX_PIXELS:
            raise ValidationError(f"{kind} pyramid base must have 1 to 8,388,608 pixels")
        encoding = image_format(source)
        if _CHANNELS.get(encoding) != image.shape[2:]:
            raise ValidationError(f"Use gray, RGB, BGR, RGBA or BGRA for {kind} pyramids")
        downscale = float(p["downscale"])
        sizes = _level_sizes(image.shape, int(p["levels"]), downscale)
        channels = image.shape[2] if image.ndim == 3 else 1
        counts = [math.prod(size) * channels for size in sizes]
        if sum(counts) > _MAX_SAMPLES:
            raise ValidationError(f"{kind} pyramid exceeds 16,777,216 samples across levels")
        sigma = downscale / 3 if p["sigma_mode"] == "auto" else float(p["sigma"])
        filtered = counts if detail else counts[:-1]
        if 2 * sum(filtered) * (2 * math.ceil(4 * sigma) + 1) > _MAX_FILTER_WORK:
            raise ValidationError("Gaussian smoothing work limit exceeded. Reduce sigma or levels.")
        if not np.isfinite(image).all():
            raise ValidationError(f"{kind} pyramid requires finite source samples")
        mode = p["sample_mode"]
        settings = {
            "downscale": downscale,
            "order": _ORDERS.index(p["interpolation"]),
            "mode": p["border"],
            "cval": float(p["border_value"]) if p["border"] == "constant" else 0.0,
            "preserve_range": mode != "float_scaled",
        }
        source_context = self.input_payloads["image"].copy()
        # Each new set describes its own levels, including when built from an existing band.
        source_context.pop("laplacian_pyramid", None)
        source_context.pop("pyramid", None)
        largest = sizes[0]
        layers = _scale_space_levels(image, sizes, sigma, settings, detail)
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
                "representation": self.representation,
                "backend": "skimage",
            }
            entry = {"level": index, "size": list(size), "to_largest": transform.tolist()}
            if detail:
                payload["pyramid"]["band_kind"] = "detail"
                payload["laplacian_pyramid"] = {
                    "model": SKIMAGE_SCALE_SPACE_MODEL,
                    "source_depth": str(image.dtype),
                    "sample_mode": mode,
                }
                entry.update(minimum=float(level.min()), maximum=float(level.max()))
            levels.append(ImageArray(level, encoding, payload))
            info.append(entry)
        images = ImagePyramid(tuple(levels))
        result = Result(
            {"images": images, "image": images.largest, "info": info},
            message=f"{len(levels)} {kind} levels · source {largest[0]} × {largest[1]}",
        )
        if detail and self.capture_graphics:
            result.graphics["Signed detail (zero is gray)"] = laplacian_preview(images.largest)
        return result


class SkimageGaussianPyramid(_SkimagePyramid):
    type_id, title = "skimage.pyramid_gaussian", "Gaussian pyramid (scikit-image)"
    description = "Build a Gaussian image set with configurable scale and level coordinates."
    preview_safe = parallel_safe = process_inputs_readonly = True


class SkimageLaplacianPyramid(_SkimagePyramid):
    type_id, title = "skimage.pyramid_laplacian", "Laplacian scale-space (scikit-image)"
    description = "Build signed Gaussian detail bands at successive image scales."
    representation = "laplacian_scale_space"
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {**_SkimagePyramid.defaults, "sample_mode": "float_raw"}
    parameter_choices = {
        **_SkimagePyramid.parameter_choices,
        "sample_mode": ("float_raw", "float_scaled"),
    }
    parameter_help = {
        **_SkimagePyramid.parameter_help,
        "sample_mode": "Signed float bands in raw source units or native scaled integer units.",
    }
    output_help = {
        "images": "Signed detail at each scale, with no coarse approximation band.",
        "image": "Signed full-resolution detail band.",
        "info": "Level sizes, pixel-center transforms and signed sample extrema.",
    }
