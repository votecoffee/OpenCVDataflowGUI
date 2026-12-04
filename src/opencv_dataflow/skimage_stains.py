"""Native scikit-image stain separation and recombination on registered planes."""

import cv2
import numpy as np

from .core import Block, Port, Result
from .images import ImageArray, convert_depth, image_format
from .parameter_validation import ValidationError
from .payloads import require_same_frame
from .processing import image_value
from .selection import selection_mask
from .skimage_regions import INSTALL
from .tickets import ticket_key

_CHANNEL_NAMES = {
    "hed": ("Hematoxylin", "Eosin", "DAB"),
    "hdx": ("Hematoxylin", "DAB", "Residual"),
    "fgx": ("Feulgen", "Light Green", "Residual"),
    "bex": ("Methyl Blue", "Eosin", "Residual"),
    "rbd": ("Fast Red", "Fast Blue", "DAB"),
    "gdx": ("Methyl Green", "DAB", "Residual"),
    "hax": ("Hematoxylin", "AEC", "Residual"),
    "bro": ("Aniline Blue", "Azocarmine", "Orange G"),
    "bpx": ("Methyl Blue", "Ponceau Fuchsin", "Residual"),
    "ahx": ("Alcian Blue", "Hematoxylin", "Residual"),
    "hpx": ("Hematoxylin", "PAS", "Residual"),
}
_FLOAT_DEPTHS = (np.float32, np.float64)
_DEPTHS = ("uint8", "uint16", "float32", "float64")
_PLANES = tuple(Port(f"channel_{index}") for index in range(3))
_MAX_PIXELS = 4_194_304


def _color():
    try:
        from skimage import color
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return color


def _check_size(image):
    rows, columns = image.shape[:2]
    if not rows or not columns or max(rows, columns) > 16_384 or rows * columns > _MAX_PIXELS:
        raise ValidationError(f"Use an image up to {_MAX_PIXELS:,} pixels and 16,384 per axis")


def _same_ticket(payloads):
    tickets = {ticket_key(p["ticket"]) for p in payloads if p.get("ticket") is not None}
    if len(tickets) > 1:
        raise ValidationError("Stain inputs belong to different tickets")


class SeparateStains(Block):
    type_id, title = "skimage.separate_stains", "Separate histology stains"
    category = block_type = "Image processing"
    subtype = "Color"
    description = "Deconvolve brightfield RGB into three floating-point stain concentration planes."
    inputs = (
        Port("image"),
        Port("mask", required=False, visual_type="mask", required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (*_PLANES, Port("info", "data"))
    defaults = {"matrix": "hed", "mask_alignment": "same_frame"}
    parameter_choices = {
        "matrix": tuple(_CHANNEL_NAMES),
        "mask_alignment": ("same_frame", "pixel_grid"),
    }
    parameter_help = {
        "matrix": "Native scikit-image stain basis, in the reported channel order.",
        "mask_alignment": "Pixel grid aligns a separately loaded mask by pixel index.",
    }
    input_help = {
        "image": "RGB or BGR brightfield image. Float samples use [0, 1]. Alpha is ignored.",
        "mask": "Optional 8-bit selection on the source grid.",
        "region": "Optional region on the source grid, intersected with the mask.",
    }
    output_help = {
        port.name: "Unscaled concentration plane. See Info for its stain name." for port in _PLANES
    }
    output_help["info"] = "Basis, channel names, input format and units."
    payload_reference = "image"
    flow_primary = tuple(port.name for port in _PLANES)
    parallel_safe = preview_safe = process_inputs_readonly = True

    def process(self, inputs):
        source = inputs["image"]
        _check_size(source)
        samples = image_value(source, (np.uint8, np.uint16, *_FLOAT_DEPTHS))
        encoding = image_format(source)
        if samples.ndim != 3 or encoding not in ("rgb", "bgr", "rgba", "bgra"):
            raise ValidationError("Use a brightfield RGB or BGR image")
        order = "rgb" if encoding.startswith("rgb") else "bgr"
        rgb = samples[..., :3] if order == "rgb" else samples[..., 2::-1]
        if rgb.dtype.kind == "f" and (rgb.min() < 0 or rgb.max() > 1):
            raise ValidationError("Float RGB intensity must be in [0, 1]")
        same_frame = self.parameters["mask_alignment"] == "same_frame"
        if "mask" in inputs and same_frame:
            _same_ticket((self.input_payloads["image"], self.input_payloads["mask"]))
        selected = selection_mask(inputs, source, match_mask_frame=same_frame)
        basis = self.parameters["matrix"]
        names = _CHANNEL_NAMES[basis]
        color = _color()
        concentrations = color.separate_stains(rgb, getattr(color, f"{basis}_from_rgb"))
        if selected is not None:
            concentrations[selected == 0] = 0
        outputs, payloads, graphics = {}, {}, {}
        descriptor = {"matrix": basis, "rgb_order": order, "rgb_depth": samples.dtype.name}
        for index, port in enumerate(_PLANES):
            plane = np.ascontiguousarray(concentrations[..., index])
            outputs[port.name] = ImageArray(plane, "gray")
            payloads[port.name] = {
                **self.input_payloads["image"],
                "stain_channel": {**descriptor, "index": index},
            }
            if self.capture_graphics:
                graphics[names[index]] = cv2.normalize(
                    plane, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
                )
        outputs["info"] = {
            **descriptor,
            "channel_names": list(names),
            "input_format": encoding,
            "units": "scikit-image stain concentration",
            "selected_pixels": samples.shape[0] * samples.shape[1]
            if selected is None
            else int(np.count_nonzero(selected)),
        }
        return Result(outputs, payloads=payloads, graphics=graphics, message=" · ".join(names))


def _plane_descriptor(payloads, requested):
    known = set()
    for index, payload in enumerate(payloads):
        tag = payload.get("stain_channel")
        if tag is None:
            continue
        if not isinstance(tag, dict) or type(tag.get("index")) is not int or tag["index"] != index:
            raise ValidationError(f"Stain plane {index} is wired to the wrong channel")
        basis, order, depth = (tag.get(key) for key in ("matrix", "rgb_order", "rgb_depth"))
        if (
            basis not in tuple(_CHANNEL_NAMES)
            or order not in ("rgb", "bgr")
            or depth not in _DEPTHS
        ):
            raise ValidationError(f"Stain plane {index} has invalid basis metadata")
        known.add((basis, order, depth))
    if len(known) > 1:
        raise ValidationError("Stain planes use different basis or source encoding metadata")
    if not known:
        if requested == "auto":
            raise ValidationError("Choose a matrix for untagged concentration planes", "matrix")
        return requested, "rgb", "float32"
    basis, order, depth = known.pop()
    if requested not in ("auto", basis):
        raise ValidationError("Configured matrix differs from the wired stain basis", "matrix")
    return basis, order, depth


class CombineStains(Block):
    type_id, title = "skimage.combine_stains", "Combine histology stains"
    category = block_type = "Image processing"
    subtype = "Color"
    description = (
        "Reconstruct a brightfield RGB image from three aligned stain concentration planes."
    )
    inputs = _PLANES
    outputs = (Port("image"), Port("info", "data"))
    defaults = {"matrix": "auto", "color_order": "source", "pixel_depth": "source"}
    parameter_choices = {
        "matrix": ("auto", *_CHANNEL_NAMES),
        "color_order": ("source", "rgb", "bgr"),
        "pixel_depth": ("source", *_DEPTHS),
    }
    parameter_help = {
        "matrix": "Auto uses wired stain metadata. Select a basis when importing untagged planes.",
        "color_order": "Source restores the original color order, or RGB for untagged planes.",
        "pixel_depth": "Source restores the original depth, or float32 for untagged planes.",
    }
    input_help = {
        port.name: "Aligned, unscaled, nonnegative float concentration plane." for port in _PLANES
    }
    output_help = {"image": "Recombined brightfield image.", "info": "Basis and output encoding."}
    payload_reference = "channel_0"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def process(self, inputs):
        sources = [inputs[port.name] for port in _PLANES]
        for source in sources:
            _check_size(source)
        require_same_frame(sources, message="Stain planes use different coordinate frames")
        planes = [image_value(source, _FLOAT_DEPTHS) for source in sources]
        if any(plane.ndim != 2 or plane.shape != planes[0].shape for plane in planes):
            raise ValidationError("Use three single-channel stain planes of the same size")
        if any(plane.min() < 0 or plane.max() > 1e6 for plane in planes):
            raise ValidationError("Use unscaled stain concentrations from 0 to 1,000,000")
        payloads = [self.input_payloads[port.name] for port in _PLANES]
        _same_ticket(payloads)
        p = self.parameters
        basis, order, depth = _plane_descriptor(payloads, p["matrix"])
        if p["color_order"] != "source":
            order = p["color_order"]
        if p["pixel_depth"] != "source":
            depth = p["pixel_depth"]

        color = _color()
        stains = np.stack(planes, axis=-1, dtype=np.float64)
        # Inverse RGB clips transmission to one even if exp saturates on an out-of-gamut edit.
        with np.errstate(over="ignore", under="ignore"):
            rgb = color.combine_stains(stains, getattr(color, f"rgb_from_{basis}"))
        encoded = convert_depth(
            rgb if order == "rgb" else rgb[..., ::-1], "unchanged" if depth == "float64" else depth
        )
        context = dict(payloads[0])
        context.pop("stain_channel", None)
        context["stain_reconstruction"] = basis
        info = {"matrix": basis, "color_order": order, "pixel_depth": depth}
        return Result(
            {"image": ImageArray(encoded, order), "info": info},
            payloads={"image": context, "info": context},
            message=f"{basis.upper()} to {order.upper()}",
        )
