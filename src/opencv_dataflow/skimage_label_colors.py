"""Render label planes without altering their inspection IDs."""

import numpy as np

from .core import Block, Port, Result
from .images import ImageArray, convert_depth, image_format
from .label_measurement import check_label_plane
from .parameter_validation import NumericRange, ValidationError
from .payloads import require_same_frame
from .processing import image_value
from .skimage_regions import INSTALL

_INT32 = np.iinfo(np.int32)
_MAX_FOREGROUND_IDS = 10_000
_MAX_AVERAGE_WORK = 64_000_000
_HIGH_CONTRAST = (
    (1.0, 0.42, 0.12),
    (0.22, 0.72, 0.95),
    (0.1, 0.83, 0.52),
    (0.78, 0.48, 0.96),
    (0.97, 0.84, 0.19),
    (0.97, 0.36, 0.53),
)


def _check_color(value, field):
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(type(item) not in (int, float) or not 0 <= item <= 1 for item in value)
    ):
        raise ValidationError("Use RGB triplets with components from 0 to 1", field)


def _normalized_underlay(image, shape):
    if image.shape[:2] != shape:
        raise ValidationError("Labels and underlay need identical width and height")
    pixels = image_value(image, (np.uint8, np.uint16, np.float32, np.float64))
    encoding = image_format(image)
    if pixels.ndim == 3:
        if encoding not in ("rgb", "rgba", "bgr", "bgra"):
            raise ValidationError("Use a gray, RGB or BGR underlay")
        pixels = pixels[..., :3] if encoding.startswith("rgb") else pixels[..., 2::-1]
    if pixels.dtype.kind == "u":
        pixels = pixels.astype(np.float32) / np.iinfo(pixels.dtype).max
    elif pixels.min() < 0 or pixels.max() > 1:
        raise ValidationError("Floating-point underlay samples must be in [0, 1]")
    return pixels


class SkimageLabelColors(Block):
    type_id, title = "skimage.label2rgb", "Colorize segmentation labels"
    category = block_type = "Image processing"
    subtype = "Color"
    description = "Overlay label colors or show each segment in its mean underlay color."
    inputs = (Port("labels"), Port("image", required=False, required_when_connected=True))
    outputs = (Port("image"), Port("labels"), Port("info", "data"))
    defaults = {
        "mode": "overlay",
        "palette": "native",
        "custom_colors": [[1.0, 0.42, 0.12], [0.22, 0.72, 0.95]],
        "label_opacity": 0.45,
        "image_opacity": 1.0,
        "saturation": 1.0,
        "background_label": 0,
        "background_mode": "underlay",
        "background_color": [0.0, 0.0, 0.0],
        "alignment": "same_frame",
        "color_order": "bgr",
        "pixel_depth": "uint8",
    }
    parameter_choices = {
        "mode": ("overlay", "avg"),
        "palette": ("native", "high_contrast", "custom"),
        "background_mode": ("underlay", "paint"),
        "alignment": ("same_frame", "pixel_grid"),
        "color_order": ("bgr", "rgb"),
        "pixel_depth": ("uint8", "uint16", "float32", "float64"),
    }
    parameter_ranges = {
        "label_opacity": NumericRange(0, 1),
        "image_opacity": NumericRange(0, 1),
        "saturation": NumericRange(0, 1),
        "background_label": NumericRange(_INT32.min, _INT32.max, whole=True),
    }
    parameter_help = {
        "mode": "Overlay paints from a palette. Avg fills each label with its mean underlay color.",
        "palette": "Overlay colors cycle in increasing foreground ID order.",
        "custom_colors": "Ordered list of 1–256 RGB triplets from 0 to 1.",
        "label_opacity": "Strength of the overlay blend. Standalone overlays use full opacity.",
        "image_opacity": "Strength of the underlay against white in overlay mode.",
        "saturation": "Underlay saturation in overlay mode. Zero makes the underlay grayscale.",
        "background_label": "The exact integer ID reserved for the background.",
        "background_mode": "Underlay shows the image background. Paint uses the chosen color.",
        "background_color": "Paint color as an RGB triplet from 0 to 1.",
        "alignment": "Pixel grid aligns an equal-size underlay by index.",
        "pixel_depth": "Float output uses [0, 1]. Integers use their full sample range.",
    }
    input_help = {
        "labels": "Single-channel uint8, uint16, int16 or int32 segmentation IDs.",
        "image": "Optional gray/RGB/BGR underlay. Required for Avg mode. Alpha is ignored.",
    }
    output_help = {
        "image": "Color rendering registered to the input label grid.",
        "labels": "Original label values and depth.",
        "info": "Rendering mode, background ID and foreground counts.",
    }
    payload_reference = "labels"
    flow_primary = ("image",)
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _check_color(p["background_color"], "background_color")
        palette = p["custom_colors"]
        if not isinstance(palette, list) or not 1 <= len(palette) <= 256:
            raise ValidationError("Use 1–256 custom colors", "custom_colors")
        for color in palette:
            _check_color(color, "custom_colors")

    def process(self, inputs):
        source, p = inputs["labels"], self.parameters
        check_label_plane(source)
        labels = np.asarray(source)
        mode = p["mode"]
        underlay = inputs.get("image")
        if underlay is not None:
            if p["alignment"] == "same_frame":
                require_same_frame((source, underlay), message="Underlay uses a different frame")
            image = _normalized_underlay(underlay, labels.shape)
        elif mode == "avg":
            raise ValidationError("Average label colors require an underlay")
        else:
            image = None

        background = int(p["background_label"])
        ids, inverse = np.unique(labels, return_inverse=True)
        foreground = ids != background
        count = int(np.count_nonzero(foreground))
        if count > _MAX_FOREGROUND_IDS:
            raise ValidationError(f"Use up to {_MAX_FOREGROUND_IDS:,} foreground IDs")
        if mode == "avg" and labels.size * count > _MAX_AVERAGE_WORK:
            raise ValidationError("Average label colors exceed the pixel-by-label work limit")
        # Reserve index zero even when the background is absent. Native overlay remaps
        # colors in its smallest integer dtype, so dense positive IDs must fit that dtype.
        ranks = np.cumsum(foreground, dtype=np.int32)
        ranks[~foreground] = 0
        dense = ranks[inverse].reshape(labels.shape)
        if mode == "avg" and image.ndim == 2:
            image = np.broadcast_to(image[..., None], (*labels.shape, 3))
        colors = {"native": None, "high_contrast": _HIGH_CONTRAST, "custom": p["custom_colors"]}
        keep_background = p["background_mode"] == "underlay"
        bg_color = None if keep_background and mode == "overlay" else p["background_color"]
        try:
            from skimage.color import label2rgb
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        rgb = label2rgb(
            dense,
            image=image,
            colors=colors[p["palette"]],
            alpha=p["label_opacity"],
            bg_label=0,
            bg_color=bg_color,
            image_alpha=p["image_opacity"],
            kind=mode,
            saturation=p["saturation"],
        )
        if mode == "avg" and keep_background:
            background_pixels = dense == 0
            rgb[background_pixels] = image[background_pixels]
        np.clip(rgb, 0, 1, out=rgb)
        order, depth = p["color_order"], p["pixel_depth"]
        ordered = rgb if order == "rgb" else rgb[..., ::-1]
        pixels = (
            ordered.astype(np.float64, copy=False)
            if depth == "float64"
            else convert_depth(ordered, depth)
        )
        return Result(
            {
                "image": ImageArray(pixels, order),
                "labels": source,
                "info": {
                    "mode": mode,
                    "background_label": background,
                    "foreground_labels": count,
                    "foreground_pixels": int(np.count_nonzero(dense)),
                    "underlay_used": image is not None,
                },
            },
            message=f"Colored {count} foreground labels",
        )
