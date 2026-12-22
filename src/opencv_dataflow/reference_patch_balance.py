"""Color correction from independent, fixed reference patches."""

import numpy as np

from .alpha_composition import linear_to_srgb, srgb_to_linear
from .color_zones import inside
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_box
from .images import ImageArray, convert_depth, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .processing import image_value
from .result_graphics import ACCEPTED, REJECTED
from .selection import selection_mask

_MAX_PIXELS = 4_194_304


def anchors(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 16:
        raise ValidationError("Configure 1–16 distinct reference patches", "patches")
    names = set()
    for value in values:
        if not isinstance(value, dict) or value.keys() != {"name", "rectangle", "linear_rgb"}:
            raise ValidationError("Supply name, rectangle and linear_rgb per patch", "patches")
        name, rectangle, rgb = value["name"], value["rectangle"], value["linear_rgb"]
        if (
            not isinstance(name, str) or not 1 <= len(name) <= 48 or not name.isprintable()
            or name.strip() != name or name in names
        ):
            raise ValidationError("Use unique printable patch names of 1–48 characters", "patches")
        names.add(name)
        if (
            not isinstance(rectangle, list) or len(rectangle) != 4
            or any(type(item) is not int or not 0 <= item <= 16384 for item in rectangle)
            or min(rectangle[2:]) == 0
        ):
            raise ValidationError(f"{name}: use whole-pixel [x, y, width, height]", "patches")
        if (
            not isinstance(rgb, list) or len(rgb) != 3
            or any(type(item) not in (float, int) or not 0 < item <= 1 for item in rgb)
        ):
            raise ValidationError(f"{name}: use three linear RGB values in (0, 1]", "patches")
        yield name, rectangle, np.asarray(rgb, np.float64)


class ReferencePatchColorBalance(Block):
    type_id, title = "calibration.reference_patch_balance", "Balance color from reference patches"
    category = block_type = "Calibration"
    subtype = "Color"
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image", required=False), Port("valid_mask", required=False, visual_type="mask"),
        Port("report", "data"),
    )
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {
        "patches": [{"name": "Reference gray", "rectangle": [0, 0, 16, 16],
                     "linear_rgb": [0.18, 0.18, 0.18]}],
        "transfer": "srgb",
        "minimum_sample": 0.02,
        "maximum_sample": 0.98,
        "minimum_pixels": 32,
        "minimum_usable_fraction": 0.8,
        "minimum_gain": 0.25,
        "maximum_gain": 4.0,
        "maximum_gain_disagreement": 0.12,
    }
    parameter_choices = {"transfer": ("srgb", "linear")}
    parameter_ranges = {
        "minimum_sample": NumericRange(1e-6, 1),
        "maximum_sample": NumericRange(0, 1),
        "minimum_pixels": NumericRange(1, _MAX_PIXELS, whole=True),
        "minimum_usable_fraction": NumericRange(0, 1),
        "minimum_gain": NumericRange(1e-6, 32),
        "maximum_gain": NumericRange(1e-6, 32),
        "maximum_gain_disagreement": NumericRange(0, 1),
    }
    parameter_help = {
        "patches": "Named [x,y,width,height] patches with taught normalized linear_rgb triplets.",
        "transfer": "Stored samples are sRGB encoded or already linear.",
        "minimum_sample": "Exclusive lower bound for each stored RGB value, normalized to [0,1].",
        "maximum_sample": "Exclusive upper bound for each stored RGB value, normalized to [0,1].",
        "minimum_pixels": "Minimum usable pixel count in every reference patch.",
        "minimum_usable_fraction": "Usable fraction of the full patch rectangle.",
        "minimum_gain": "Smallest acceptable channel gain from any patch.",
        "maximum_gain": "Largest acceptable channel gain from any patch.",
        "maximum_gain_disagreement": "Maximum relative deviation from the median channel gain.",
    }
    input_help = {
        "image": "RGB or BGR capture, optionally with straight alpha, on the taught pixel grid.",
        "mask": "Optional fitting selection applied to the reference patches.",
        "region": "Optional fitting region intersected with the patch rectangles.",
    }
    output_help = {
        "image": "Corrected original image. A reference hold withholds this output.",
        "valid_mask": "Coverage after excluding input clipping and gamut overflow.",
        "report": "Observed linear RGB, per-patch gains, agreement and reasons for a hold.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if sum(w * h for _, (_, _, w, h), _ in anchors(p["patches"])) > _MAX_PIXELS:
            raise ValidationError("Reference patch area exceeds 4,194,304 pixels", "patches")
        if p["minimum_sample"] >= p["maximum_sample"]:
            raise ValidationError(
                "Minimum sample must be below maximum sample", "minimum_sample", "maximum_sample",
            )
        if p["minimum_gain"] > p["maximum_gain"]:
            raise ValidationError("Minimum gain exceeds maximum", "minimum_gain", "maximum_gain")

    def process(self, inputs):
        p, source = self.parameters, inputs["image"]
        encoding = image_format(source)
        if (
            encoding not in ("bgr", "rgb", "bgra", "rgba")
            or source.ndim != 3 or source.shape[2] != len(encoding)
        ):
            raise ValidationError("Use RGB or BGR with optional straight alpha", "image")
        if source.shape[0] * source.shape[1] > _MAX_PIXELS:
            raise ValidationError("Reference patch balance supports at most 4,194,304 pixels")
        if self.input_payloads["image"].get("alpha_representation") == "premultiplied":
            raise ValidationError("Unassociate alpha before measuring reference colors")
        require_same_frame(
            [ValuePacket(inputs[key], self.input_payloads[key]) for key in inputs],
            message="Reference selections must use the same capture grid",
        )
        raw = image_value(source, (np.uint8, np.uint16, np.float32))
        unit = convert_depth(raw, "float32")
        if unit.min() < 0 or unit.max() > 1:
            raise ValidationError("Floating-point color samples must be in [0,1]")
        bgr = encoding in ("bgr", "bgra")
        rgb = unit[..., :3]
        if bgr:
            rgb = rgb[..., ::-1]
        usable = ((rgb > p["minimum_sample"]) & (rgb < p["maximum_sample"])).all(axis=2)
        if raw.shape[2] == 4:
            usable &= unit[..., 3] > 0
        chosen = selection_mask(inputs, source)
        fitting = usable if chosen is None else usable & (chosen != 0)
        linear = srgb_to_linear(rgb) if p["transfer"] == "srgb" else rgb

        rows, patch_gains = [], []
        for name, rect, reference in anchors(p["patches"]):
            x, y, w, h = rect
            row = {
                "name": name, "rectangle": rect, "target_linear_rgb": reference.tolist(),
                "usable_pixels": 0, "usable_fraction": 0.0, "observed_linear_rgb": None,
                "gain_rgb": None, "relative_disagreement": None, "reason": None,
            }
            rows.append(row)
            if not inside(rect, raw.shape[1], raw.shape[0]):
                row["reason"] = "color_anchor_outside"
                continue
            patch = linear[y:y + h, x:x + w][fitting[y:y + h, x:x + w]]
            row.update(usable_pixels=len(patch), usable_fraction=len(patch) / (w * h))
            if (
                len(patch) < p["minimum_pixels"]
                or row["usable_fraction"] < p["minimum_usable_fraction"]
            ):
                row["reason"] = "color_anchor_coverage"
                continue
            median = np.median(patch, axis=0).astype(np.float64)
            gain = reference / median
            row.update(observed_linear_rgb=median.tolist(), gain_rgb=gain.tolist())
            if np.any((gain < p["minimum_gain"]) | (gain > p["maximum_gain"])):
                row["reason"] = "color_anchor_gain"
            patch_gains.append(gain)

        combined = np.median(patch_gains, axis=0) if len(patch_gains) == len(rows) else None
        if combined is not None:
            for row, gain in zip(rows, patch_gains, strict=True):
                delta = float(np.max(np.abs(gain / combined - 1)))
                row["relative_disagreement"] = delta
                if row["reason"] is None and delta > p["maximum_gain_disagreement"]:
                    row["reason"] = "color_anchor_disagreement"

        descriptions = {
            "color_anchor_outside": "reference patch lies outside the image",
            "color_anchor_coverage": "too few usable reference pixels",
            "color_anchor_gain": "required channel gain is outside the limits",
            "color_anchor_disagreement": "reference gain disagrees with the other patches",
        }
        reasons = [
            {"code": row["reason"], "message": f'{row["name"]}: {descriptions[row["reason"]]}'}
            for row in rows if row["reason"]
        ]
        image = valid = NO_VALUE
        valid_fraction = None
        if not reasons:
            adjusted = linear * combined.astype(np.float32)
            usable &= (adjusted <= 1).all(axis=2)
            adjusted = np.clip(adjusted, 0, 1)
            corrected = linear_to_srgb(adjusted) if p["transfer"] == "srgb" else adjusted
            if bgr:
                corrected = corrected[..., ::-1]
            converted = raw.copy()
            if raw.dtype.kind in "ui":
                corrected = np.rint(corrected * np.iinfo(raw.dtype).max)
            converted[..., :3] = corrected
            image = ImageArray(converted, encoding)
            valid = usable.astype(np.uint8) * 255
            valid_fraction = float(usable.mean())

        objects = []
        if self.generate_graphics:
            for row in rows:
                rect = row["rectangle"]
                if inside(rect, raw.shape[1], raw.shape[0]):
                    objects.append(graphic_box(*rect, REJECTED if row["reason"] else ACCEPTED))
        return Result(
            {
                "image": image, "valid_mask": valid,
                "report": {
                    "model": "reference_patch_color_balance_v1", "transfer": p["transfer"],
                    "patches": rows, "applied_gain_rgb": None if reasons else combined.tolist(),
                    "valid_fraction": valid_fraction, "passed": not reasons,
                    "fail_reasons": reasons,
                },
            },
            drawings={"Reference patches": GraphicDrawing(tuple(objects))} if objects else {},
            passed=not reasons,
            message="Color balance held" if reasons else "Reference color balance applied",
            fail_reasons=reasons,
        )
