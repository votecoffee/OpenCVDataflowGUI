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
_TILE_FIELDS = {"grid", "maximum_delta_e"}
_LAB_CHANNELS = ("L*", "a*", "b*")
_INSUFFICIENT_COVERAGE = (235, 166, 35)


def read_zones(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 32:
        raise ValidationError("Configure 1–32 color zones", "zones")
    names = set()
    for zone in values:
        if (
            not isinstance(zone, dict) or not _FIELDS <= zone.keys()
            or zone.keys() - (_FIELDS | {"tiles", "maximum_lab_stddev"})
        ):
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
        tiles = None
        if "tiles" in zone:
            tiles = zone["tiles"]
            if not isinstance(tiles, dict) or tiles.keys() != _TILE_FIELDS:
                raise ValidationError(f"{name}: tiles need grid and maximum_delta_e", "zones")
            grid, tile_limit = tiles["grid"], tiles["maximum_delta_e"]
            if (
                not isinstance(grid, list) or len(grid) != 2
                or any(
                    type(size) is not int or not 1 <= size <= min(8, extent)
                    for size, extent in zip(grid, rect[2:])
                )
            ):
                raise ValidationError(
                    f"{name}: use 1–8 tile columns and rows that fit the rectangle", "zones"
                )
            if type(tile_limit) not in (int, float) or not 0 <= tile_limit <= 200:
                raise ValidationError(f"{name}: tile maximum_delta_e must be in [0, 200]", "zones")
        spread = zone.get("maximum_lab_stddev")
        if "maximum_lab_stddev" in zone and (
            not isinstance(spread, list) or len(spread) != 3
            or any(
                value is not None and (type(value) not in (int, float) or not 0 <= value <= 1000)
                for value in spread
            )
        ):
            raise ValidationError(
                f"{name}: maximum_lab_stddev needs three Lab limits "
                "in [0, 1000] or null per channel",
                "zones",
            )
        yield name, tuple(rect), reference, float(limit), tiles, spread


def inside(rect, width, height):
    x, y, w, h = rect
    return x + w <= width and y + h <= height


def evaluate_tiles(pixels, usable, rect, reference, spec, parameters):
    x, y, width, height = rect
    columns, rows = spec["grid"]
    limit = spec["maximum_delta_e"]
    measurements = []
    for tile_row in range(rows):
        top = tile_row * height // rows
        bottom = (tile_row + 1) * height // rows
        for column in range(columns):
            left = column * width // columns
            right = (column + 1) * width // columns
            region = np.s_[top:bottom, left:right]
            valid = usable[region]
            count = int(np.count_nonzero(valid))
            fraction = count / valid.size
            distance, reason = None, None
            if not count or fraction < parameters["minimum_usable_fraction"]:
                reason = "color_zone_tile_insufficient_pixels"
            else:
                average = np.asarray(cv2.mean(pixels[region], mask=valid.astype(np.uint8))[:3])
                distance = lab_distance(reference, average, parameters["metric"], (1.0, 1.0, 1.0))
                if distance > limit:
                    reason = "color_zone_tile_delta_e"
            measurements.append({
                "column": column, "row": tile_row,
                "rectangle": [x + left, y + top, right - left, bottom - top],
                "usable_pixels": count, "usable_fraction": fraction,
                "delta_e": distance, "passed": reason is None, "reason": reason,
            })
    distances = [tile["delta_e"] for tile in measurements if tile["delta_e"] is not None]
    return {
        "grid": list(spec["grid"]),
        "maximum_delta_e": limit,
        "maximum_measured_delta_e": max(distances, default=None),
        "tiles": measurements,
    }


def evaluate_zone(zone, lab, mask, parameters):
    name, rect, reference, limit, tiles, spread = zone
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
    if spread is not None:
        row["maximum_lab_stddev"] = list(spread)
        row["stddev_exceeded_channels"] = None
    if not inside(rect, lab.shape[1], lab.shape[0]):
        return row, [("color_zone_outside_image", "zone lies outside the image")]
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
        return row, [("color_zone_insufficient_pixels", f"only {count} of {total} pixels usable")]
    mean, deviation = cv2.meanStdDev(pixels, mask=usable.astype(np.uint8))
    mean = mean.ravel()
    stddev = deviation.ravel().tolist()
    distance = lab_distance(reference, mean, parameters["metric"], (1.0, 1.0, 1.0))
    row.update(
        mean_lab=mean.tolist(), standard_deviation_lab=stddev, delta_e=distance
    )
    failures = []
    if distance > limit:
        failures.append(("color_zone_delta_e", f"Delta E {distance:.2f} exceeds {limit:g}"))
    if spread is not None:
        exceeded = [
            channel for channel, value, ceiling in zip(_LAB_CHANNELS, stddev, spread, strict=True)
            if ceiling is not None and value > ceiling
        ]
        row["stddev_exceeded_channels"] = exceeded
        if exceeded:
            failures.append((
                "color_zone_nonuniform",
                f"Lab standard deviation exceeds the limit on {', '.join(exceeded)}",
            ))
    if tiles is not None:
        local = evaluate_tiles(pixels, usable, rect, reference, tiles, parameters)
        row["local"] = local
        for code, detail in (
            ("color_zone_tile_insufficient_pixels", "Insufficient usable coverage"),
            ("color_zone_tile_delta_e", "Local Delta E exceeds the limit"),
        ):
            rejected = sum(tile["reason"] == code for tile in local["tiles"])
            if rejected:
                failures.append((code, f"{detail} in {rejected} of {len(local['tiles'])} tiles"))
    return row, failures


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
        "maximum_delta_e. Optional tiles sets a [columns, rows] grid and maximum_delta_e per tile. "
        "Optional maximum_lab_stddev sets [L*, a*, b*] standard deviation limits. "
        "Use null for an unchecked channel. "
        "All zones must pass.",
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
        "report": "Per-zone Lab, coverage, Delta E and any enabled tile or variation checks.",
        "matched": "True only when every taught zone has adequate coverage and passes.",
    }
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        zones = list(read_zones(p["zones"]))
        if sum(rect[2] * rect[3] for _, rect, *_ in zones) > _MAX_PIXELS:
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
            row, failures = evaluate_zone(zone, lab, mask, p)
            row.update(passed=not failures, reason=failures[0][0] if failures else None)
            rows.append(row)
            name, rect, *_ = zone
            reasons.extend(
                {"code": code, "message": f"{name}: {detail}"} for code, detail in failures
            )
            if self.generate_graphics and inside(rect, lab.shape[1], lab.shape[0]):
                x, y, w, h = rect
                color = ACCEPTED if row["passed"] else REJECTED
                label = f"{name}: {row['delta_e']:.2f}" if row["delta_e"] is not None else name
                if row.get("stddev_exceeded_channels"):
                    label += f" / uneven {', '.join(row['stddev_exceeded_channels'])}"
                boxes = [
                    graphic_box(*tile["rectangle"],
                                REJECTED if tile["delta_e"] is not None else _INSUFFICIENT_COVERAGE)
                    for tile in row.get("local", {}).get("tiles", ()) if not tile["passed"]
                ]
                graphics[name] = GraphicDrawing((
                    graphic_box(x, y, w, h, color),
                    graphic_object("label", [(x, y)], color, text=label),
                    *boxes,
                ))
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
