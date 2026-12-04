"""Scikit-image swirl with explicit destination-to-source coordinates."""

import math

import numpy as np

from .core import Port, Result
from .graphics_layers import GraphicDrawing, graphic_object
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import frame
from .processing import ImageTool, image_value
from .remap_maps import COORDINATE_MAP_TAG, _signature
from .result_graphics import ACCEPTED
from .skimage_regions import INSTALL

_ORDERS = ("nearest", "linear", "quadratic", "cubic", "quartic", "quintic")
_MAX_AXIS = 8192
_MAX_PIXELS = 2_097_152
_MAX_SAMPLES = 4_194_304
_CENTER_LIMIT = NumericRange(0, _MAX_AXIS - 1)


def _center(value):
    if isinstance(value, list) and not value:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise ValidationError("Use [x,y] pixel coordinates or an empty list for auto", "center")
    return [_CENTER_LIMIT.check(v, "Center", "center") for v in value]


def _donor_coordinates(size, center, strength, radius, rotation):
    width, height = size
    y, x = np.ogrid[:height, :width]
    dx, dy = x - center[0], y - center[1]
    rho = np.hypot(dx, dy)
    # The swirl radius is where the exponential falls to approximately 1/1000.
    decay = radius / 5 * math.log(2)
    theta = rotation + strength * np.exp(-rho / decay) + np.arctan2(dy, dx)
    return center[0] + rho * np.cos(theta), center[1] + rho * np.sin(theta)


class SwirlWarp(ImageTool):
    type_id, title, subtype = "skimage.swirl", "Swirl image", "Geometry"
    description = "Apply a radial twist and emit its inverse sampling coordinates."
    outputs = (
        Port("image"),
        Port("valid_mask", visual_type="mask"),
        Port("map_x"),
        Port("map_y"),
        Port("report", "data"),
    )
    defaults = {
        "center": [],
        "strength": 1.0,
        "radius": 100.0,
        "rotation_degrees": 0.0,
        "width": 0,
        "height": 0,
        "interpolation": "linear",
        "border": "reflect",
        "border_value": 0.0,
        "clip": True,
    }
    parameter_choices = {
        "interpolation": _ORDERS,
        "border": ("constant", "edge", "symmetric", "reflect", "wrap"),
    }
    parameter_ranges = {
        "strength": NumericRange(-100, 100),
        "radius": NumericRange(0.001, 32766),
        "rotation_degrees": NumericRange(-3600, 3600),
        "width": NumericRange(0, _MAX_AXIS, whole=True),
        "height": NumericRange(0, _MAX_AXIS, whole=True),
        "border_value": NumericRange(),
    }
    parameter_help = {
        "center": "Source [x,y] center in pixels. Empty uses [source width/2, source height/2].",
        "strength": "Twist at the center in radians. Negative values reverse the twist.",
        "radius": "Distance in pixels at which the twist falls to about 0.1% of its strength.",
        "rotation_degrees": "Additional angle in degrees applied to the sampling coordinates.",
        "width": "Output width. Zero uses the source width.",
        "height": "Output height. Zero uses the source height.",
        "interpolation": "Native spline order zero through five. Use nearest for masks.",
        "border": "Native scikit-image padding used when the sampler reaches beyond the source.",
        "border_value": "Fill for the constant border, in source intensity units.",
        "clip": "Restrict interpolation to the source intensity range, including constant fill.",
    }
    output_help = {
        "image": "Swirled pixels with the original dtype, channel encoding and ticket.",
        "valid_mask": "255 where the donor pixel center is within the original source grid.",
        "map_x": "Source columns before padding. Float32 in target pixel order.",
        "map_y": "Source rows before padding. Float32 in target pixel order.",
        "report": "Effective geometry and sampling settings, source frame and valid coverage.",
    }
    payload_reference = "image"
    flow_primary = ("image",)
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _center(p["center"])
        if type(p["clip"]) is not bool:
            raise ValidationError("Clip must be on or off", "clip")

    def process(self, inputs):
        p = self.parameters
        source = inputs["image"]
        source_size = list(source.shape[1::-1])
        width = int(p["width"]) or source_size[0]
        height = int(p["height"]) or source_size[1]
        output_size = [width, height]
        channels = source.shape[2] if source.ndim == 3 else 1
        for size in (source_size, output_size):
            pixels = math.prod(size)
            if (
                min(size) < 2
                or max(size) > _MAX_AXIS
                or pixels > _MAX_PIXELS
                or pixels * channels > _MAX_SAMPLES
            ):
                raise ValidationError(
                    "Use grids of 2–8192 pixels per axis, up to 2,097,152 pixels "
                    "and 4,194,304 channel samples"
                )
        values = image_value(source)
        center = _center(p["center"]) or [axis / 2 for axis in source_size]
        if any(c > axis - 1 for c, axis in zip(center, source_size, strict=True)):
            raise ValidationError("Center must be in the source pixel grid", "center")
        strength, radius = float(p["strength"]), float(p["radius"])
        degrees = float(p["rotation_degrees"])
        rotation = math.radians(degrees)
        order = _ORDERS.index(p["interpolation"])
        border, fill = p["border"], float(p["border_value"])
        integer = values.dtype.kind in "iu"
        limits = np.iinfo(values.dtype) if integer else np.finfo(values.dtype)
        if border == "constant" and not limits.min <= fill <= limits.max:
            raise ValidationError("Constant fill must fit the source sample range", "border_value")
        try:
            from skimage.transform import swirl
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        warped = swirl(
            values,
            center=center,
            strength=strength,
            radius=radius,
            rotation=rotation,
            output_shape=(height, width),
            order=order,
            mode=border,
            cval=fill if border == "constant" else 0,
            clip=p["clip"],
            preserve_range=True,
        )
        if not np.isfinite(warped).all():
            raise ValidationError("Swirl interpolation returned nonfinite samples")
        if integer and warped.dtype != values.dtype:
            warped = np.rint(warped).clip(limits.min, limits.max)

        mx, my = _donor_coordinates(output_size, center, strength, radius, rotation)
        # Polar round-off can put an exact edge center just outside the input grid.
        valid = (
            (mx >= -1e-9)
            & (mx <= source_size[0] - 1 + 1e-9)
            & (my >= -1e-9)
            & (my <= source_size[1] - 1 + 1e-9)
        )
        count = int(valid.sum())
        source_context = self.input_payloads["image"]
        source_spatial = source_context["spatial"]
        identity = {
            "model": "image_swirl_v1",
            "source_spatial": source_spatial,
            "output_size": output_size,
            "center": center,
            "strength": strength,
            "radius": radius,
            "rotation_degrees": degrees,
        }
        if source_spatial["root_id"] is None:
            identity["anonymous_source_owner"] = self.id
        signature = _signature(identity)
        output_spatial = frame(output_size, f"swirl:{signature}")
        context = {"spatial": output_spatial}
        image_context = {
            key: value
            for key, value in source_context.items()
            if key not in ("spatial", "pyramid", COORDINATE_MAP_TAG)
        }
        image_context.update(context)
        binding = {
            "model": "image_coordinate_map_v1",
            "id": signature,
            "source_size": source_size,
            "output_size": output_size,
            "source_spatial": source_spatial,
            "output_spatial": output_spatial,
        }
        report = {
            **identity,
            "direction": "output_to_input",
            "output_spatial": output_spatial,
            "map_id": signature,
            "interpolation": p["interpolation"],
            "order": order,
            "border": border,
            "border_value": fill if border == "constant" else None,
            "clip": p["clip"],
            "valid_pixels": count,
            "total_pixels": valid.size,
            "valid_fraction": count / valid.size,
        }
        drawings = {}
        if self.generate_graphics and center[0] < width and center[1] < height:
            marker = graphic_object("marker", (center,), ACCEPTED)
            drawings["Swirl center"] = GraphicDrawing((marker,), "image", from_output=True)
        return Result(
            {
                "image": ImageArray(warped.astype(values.dtype, copy=False), image_format(source)),
                "valid_mask": ImageArray(valid.astype(np.uint8) * 255, "gray"),
                "map_x": ImageArray(mx.astype(np.float32), "gray"),
                "map_y": ImageArray(my.astype(np.float32), "gray"),
                "report": report,
            },
            payloads={
                "image": image_context,
                "valid_mask": context,
                "map_x": {**context, COORDINATE_MAP_TAG: {**binding, "axis": "x"}},
                "map_y": {**context, COORDINATE_MAP_TAG: {**binding, "axis": "y"}},
                "report": context,
            },
            drawings=drawings,
            message=f"{count}/{valid.size} donor centers inside source",
        )
