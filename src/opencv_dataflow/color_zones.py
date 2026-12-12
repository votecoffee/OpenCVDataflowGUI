"""Check taught colors in named image-space zones and explain failed measurements."""

import cv2
import numpy as np

from .color_measurement import image_lab, lab_distance, lab_value
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_box, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import ValuePacket, require_same_frame
from .result_graphics import ACCEPTED, REJECTED
from .selection import SELECTION_INPUTS, selection_mask

_MAX_PIXELS = 16_777_216
_FIELDS = {"name", "rectangle", "reference_lab", "maximum_delta_e"}


def read_zones(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 32:
        raise ValidationError("Configure 1–32 color zones", "zones")
    names = set()
    for zone in values:
        if not isinstance(zone, dict) or zone.keys() != _FIELDS:
            raise ValidationError(
                "Each zone needs name, rectangle, reference_lab and maximum_delta_e", "zones"
            )
        name, rect, limit = zone["name"], zone["rectangle"], zone["maximum_delta_e"]
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 48
            or name.strip() != name
            or not name.isprintable()
            or name in names
        ):
            raise ValidationError("Use unique, printable zone names of 1–48 characters", "zones")
        names.add(name)
        if (
            not isinstance(rect, list)
            or len(rect) != 4
            or any(type(item) is not int or not 0 <= item <= 16384 for item in rect)
            or min(rect[2:]) <= 0
        ):
            raise ValidationError(f"{name}: use a whole-pixel [x, y, width, height]", "zones")
        if type(limit) not in (int, float) or not 0 <= limit <= 200:
            raise ValidationError(f"{name}: maximum_delta_e must be in [0, 200]", "zones")
        raw = zone["reference_lab"]
        try:
            if (
                not isinstance(raw, list)
                or len(raw) != 3
                or any(type(v) not in (int, float) for v in raw)
            ):
                raise ValueError("Use numeric Lab channels")
            reference = lab_value(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError(f"{name}: invalid Lab reference ({exc})", "zones") from exc
        yield name, tuple(rect), reference, float(limit)


def inside(rect, width, height):
    x, y, w, h = rect
    return x + w <= width and y + h <= height


def evaluate_zone(zone, lab, mask, parameters):
    name, rect, reference, limit = zone
    x, y, width, height = rect
    total = width * height
    row = {
        "name": name,
        "rectangle": list(rect),
        "reference_lab": reference.tolist(),
        "maximum_delta_e": limit,
        "total_pixels": total,
        "selected_pixels": 0,
        "usable_pixels": 0,
        "usable_fraction": 0.0,
        "mean_lab": None,
        "standard_deviation_lab": None,
        "delta_e": None,
    }
    if not inside(rect, lab.shape[1], lab.shape[0]):
        return row, "color_zone_outside_image", "zone lies outside the image"
    pixels = lab[y : y + height, x : x + width]
    lightness = pixels[..., 0]
    usable = (lightness >= parameters["minimum_lightness"]) & (
        lightness <= parameters["maximum_lightness"]
    )
    row["selected_pixels"] = total
    if mask is not None:
        selection = mask[y : y + height, x : x + width]
        row["selected_pixels"] = cv2.countNonZero(selection)
        usable &= selection != 0
    count = int(np.count_nonzero(usable))
    fraction = count / total
    row.update(usable_pixels=count, usable_fraction=fraction)
    if count < parameters["minimum_pixels"] or fraction < parameters["minimum_usable_fraction"]:
        return row, "color_zone_insufficient_pixels", f"only {count} of {total} pixels usable"
    mean, deviation = cv2.meanStdDev(pixels, mask=usable.astype(np.uint8))
    mean = mean.ravel()
    distance = lab_distance(reference, mean, parameters["metric"], (1.0, 1.0, 1.0))
    row.update(
        mean_lab=mean.tolist(), standard_deviation_lab=deviation.ravel().tolist(), delta_e=distance
    )
    if distance > limit:
        return row, "color_zone_delta_e", f"Delta E {distance:.2f} exceeds {limit:g}"
    return row, None, ""


class VerifyColorZones(Block):
    type_id, title = "inspect.verify_color_zones", "Verify Lab color zones"
    category = block_type = "Inspection"
    subtype = "Color measurements"
    description = "Compare named image zones with individual taught Lab colors and tolerances."
    inputs = SELECTION_INPUTS
    outputs = (Port("image"), Port("report", "data"), Port("matched", "boolean"))
    defaults = {
        "zones": [
            {
                "name": "Sample",
                "rectangle": [0, 0, 16, 16],
                "reference_lab": [50.0, 0.0, 0.0],
                "maximum_delta_e": 5.0,
            }
        ],
        "metric": "ciede2000",
        "minimum_pixels": 16,
        "minimum_usable_fraction": 0.75,
        "minimum_lightness": 0.0,
        "maximum_lightness": 100.0,
    }
    parameter_choices = {"metric": ("ciede2000", "cie76")}
    parameter_ranges = {
        "minimum_pixels": NumericRange(1, _MAX_PIXELS, whole=True),
        "minimum_usable_fraction": NumericRange(0, 1),
        "minimum_lightness": NumericRange(0, 100),
        "maximum_lightness": NumericRange(0, 100),
    }
    parameter_help = {
        "zones": "JSON list of named [x,y,width,height] rectangles with reference_lab and "
        "maximum_delta_e. All zones must pass.",
        "metric": "Choose CIEDE2000 with standard weights or CIE76.",
        "minimum_pixels": "Minimum number of usable pixels in every zone.",
        "minimum_usable_fraction": "Minimum usable fraction of the full rectangle, before masking.",
        "minimum_lightness": "Inclusive lower L* gate. Pixels below it are excluded.",
        "maximum_lightness": "Inclusive upper L* gate. Pixels above it are excluded.",
    }
    input_help = {
        "image": "Registered capture in the pixel grid used by the zone recipe.",
        "mask": "Optional uint8 mask of usable pixels, in the same capture grid.",
        "region": "Optional spatial selection applied to all taught rectangles.",
    }
    output_help = {
        "image": "Original image and drawable outlines for the inspected rectangles.",
        "report": "Per-zone coverage, mean and deviation in Lab, Delta E, and failure reasons.",
        "matched": "True only when every taught zone has adequate coverage and passes.",
    }
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        zones = list(read_zones(p["zones"]))
        if sum(rect[2] * rect[3] for _, rect, _, _ in zones) > _MAX_PIXELS:
            raise ValidationError("The combined zone area exceeds 16,777,216 pixels", "zones")
        if p["minimum_lightness"] > p["maximum_lightness"]:
            raise ValidationError(
                "Minimum L* cannot exceed maximum L*", "minimum_lightness", "maximum_lightness"
            )

    def process(self, inputs):
        p = self.parameters
        source = inputs["image"]
        if source.shape[0] * source.shape[1] > _MAX_PIXELS:
            raise ValidationError("Color zone verification supports at most 16,777,216 pixels")
        require_same_frame(
            [ValuePacket(inputs[key], self.input_payloads[key]) for key in inputs],
            message="Color zone selections must use the same capture grid",
        )
        mask = selection_mask(inputs, source)
        lab = image_lab(source)
        rows, reasons, graphics = [], [], {}
        for zone in read_zones(p["zones"]):
            row, reason, detail = evaluate_zone(zone, lab, mask, p)
            row.update(passed=reason is None, reason=reason)
            rows.append(row)
            name, rect, _, _ = zone
            if reason:
                reasons.append({"code": reason, "message": f"{name}: {detail}"})
            if self.generate_graphics and inside(rect, lab.shape[1], lab.shape[0]):
                x, y, w, h = rect
                color = ACCEPTED if reason is None else REJECTED
                label = f"{name}: {row['delta_e']:.2f}" if row["delta_e"] is not None else name
                graphics[name] = GraphicDrawing(
                    (
                        graphic_box(x, y, w, h, color),
                        graphic_object("label", [(x, y)], color, text=label),
                    )
                )
        passed = not reasons
        report = {
            "model": "color_zone_check_v1",
            "metric": p["metric"],
            "passed": passed,
            "zones": rows,
        }
        return Result(
            {"image": source, "report": report, "matched": passed},
            passed=passed,
            fail_reasons=reasons,
            drawings=graphics,
            message=f"{sum(row['passed'] for row in rows)} of {len(rows)} color zones passed",
        )
