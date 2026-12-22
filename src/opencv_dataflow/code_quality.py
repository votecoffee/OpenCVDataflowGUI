"""Camera-image scan-profile preflight for decoded Code 128 symbols."""

import math
from itertools import groupby

import cv2
import numpy as np

from .core import Block, Port, Result
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .processing import gray_image
from .result_graphics import ACCEPTED, REJECTED
from .tickets import ticket_key

_MAX_CODES = 16
_MAX_SPAN = 4096
_CAUSES = {
    "code_preflight_unresolved": "Bar/space transitions could not be measured",
    "code_preflight_contrast": "Image contrast is below the minimum",
    "code_preflight_resolution": "Source pixels per module are below the minimum",
    "code_preflight_width": "Bar or space widths vary from the inferred module grid",
    "code_preflight_quiet_zone": "The measured light margin is too short on one or both sides",
}


def checked_code_inputs(block, inputs):
    image, codes = inputs["image"], inputs["codes"]
    codes_context = block.input_payloads["codes"]
    require_same_frame(
        (image, ValuePacket(None, codes_context)),
        message="Code corners must share the image frame",
    )
    image_ticket = block.input_payloads["image"].get("ticket")
    code_ticket = codes_context.get("ticket")
    if (
        image_ticket is not None
        and code_ticket is not None
        and ticket_key(image_ticket) != ticket_key(code_ticket)
    ):
        raise ValidationError("Code corners must belong to the current image ticket")
    if (
        not isinstance(codes, list)
        or len(codes) > _MAX_CODES
        or any(
            not isinstance(code, dict)
            or not isinstance(code.get("text"), str)
            or len(code["text"]) > 4096
            for code in codes
        )
    ):
        raise ValidationError(
            f"Connect up to {_MAX_CODES} code records with text up to 4096 characters"
        )
    return image, codes


def symbol_quad(record, label="Code 128"):
    try:
        quad = np.asarray(record.get("corners"), dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(f"{label} requires four ordered numeric corners") from error
    if (
        quad.shape != (4, 2)
        or not np.isfinite(quad).all()
        or np.max(np.abs(quad)) > 1_000_000
        or not cv2.isContourConvex(quad)
        or cv2.contourArea(quad) < 2
    ):
        raise ValidationError(f"{label} requires four ordered corners around a convex symbol")
    return quad


def scan_image(gray, quad, parameters):
    height, width = gray.shape
    if max(height, width) >= 32767:
        raise ValidationError("Use an image smaller than OpenCV's 32767-pixel remap limit")
    spans = np.linalg.norm(quad[[1, 2]] - quad[[0, 3]], axis=1)
    span = float(max(spans))
    if span > _MAX_SPAN:
        raise ValidationError(f"Code 128 scan spans are limited to {_MAX_SPAN} source pixels")
    border = parameters["margin_search_fraction"]
    steps = min(32765, max(32, math.ceil((1 + 2 * border) * span * 4)))
    u = np.linspace(-border, 1 + border, steps + 1)
    v = np.linspace(0.25, 0.75, int(parameters["scanlines"]))
    unit_quad = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    matrix = cv2.getPerspectiveTransform(unit_quad, quad)
    grid_x, grid_y = np.meshgrid(u, v)
    denominator = matrix[2, 0] * grid_x + matrix[2, 1] * grid_y + matrix[2, 2]
    if not (np.all(denominator > 1e-9) or np.all(denominator < -1e-9)):
        raise ValidationError("Search margins cross the barcode projection horizon")
    points = cv2.perspectiveTransform(np.dstack((grid_x, grid_y)), matrix)
    px, py = points[..., 0], points[..., 1]
    valid = (px >= 0) & (px <= width - 1) & (py >= 0) & (py <= height - 1)
    samples = cv2.remap(gray, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR)
    return u, v, points, samples, valid


def measured_edges(u, values, valid, core, level):
    dark = (values < level) & valid
    dark_core = np.flatnonzero(dark & core)
    transitions = np.flatnonzero((dark[:-1] != dark[1:]) & valid[:-1] & valid[1:])
    if not dark_core.size or not transitions.size:
        return None
    a = np.searchsorted(transitions, dark_core[0]) - 1
    b = np.searchsorted(transitions, dark_core[-1])
    if a < 0 or b == len(transitions):
        return None
    left = values[transitions]
    right = values[transitions + 1]
    edges = u[transitions] + (level - left) / (right - left) * (u[1] - u[0])
    return edges, int(a), int(b)


def profile_metrics(u, points, image_values, valid):
    core = (u >= 0) & (u <= 1)
    if not np.all(valid[core]):
        return {}
    values = image_values.astype(np.float64) / 255
    low, high = np.quantile(values[core], [0.1, 0.9])
    contrast = float(high - low)
    report = {"image_contrast": contrast}
    if contrast <= 0:
        return report
    measured = measured_edges(u, values, valid, core, (low + high) / 2)
    if measured is None:
        return report
    edges, a, b = measured
    runs = b - a
    # Code 128 uses six elements and eleven modules per symbol character.
    # The stop pattern uses seven elements and thirteen modules.
    chars, remainder = divmod(runs - 7, 6)
    if remainder or chars < 2:
        return report
    modules = 11 * chars + 13
    first, last = edges[a], edges[b]
    pitch = (last - first) / modules
    if pitch <= 0:
        return report
    widths = np.diff(edges[a : b + 1]) / pitch
    nearest_widths = np.clip(np.rint(widths), 1, 4)
    start, end = np.flatnonzero(valid)[[0, -1]]
    left_bounded, right_bounded = a > 0, b + 1 < len(edges)
    left = edges[a - 1] if left_bounded else u[start]
    right = edges[b + 1] if right_bounded else u[end]
    start_xy = [np.interp(first, u, points[:, axis]) for axis in (0, 1)]
    end_xy = [np.interp(last, u, points[:, axis]) for axis in (0, 1)]
    span = math.dist(start_xy, end_xy)
    report.update(
        estimated_modules=modules,
        mean_pixels_per_module=float(span / modules),
        width_error_p95_modules=float(np.quantile(np.abs(widths - nearest_widths), 0.95)),
        left_quiet_modules=float((first - left) / pitch),
        right_quiet_modules=float((right - last) / pitch),
        left_quiet_censored=not left_bounded,
        right_quiet_censored=not right_bounded,
    )
    return report


def profile_reasons(profile, params):
    reasons = []
    if "image_contrast" in profile and profile["image_contrast"] < params["minimum_image_contrast"]:
        reasons.append("code_preflight_contrast")
    if "estimated_modules" not in profile:
        return [*reasons, "code_preflight_unresolved"]
    if profile["mean_pixels_per_module"] < params["minimum_pixels_per_module"]:
        reasons.append("code_preflight_resolution")
    if profile["width_error_p95_modules"] > params["maximum_width_error_modules"]:
        reasons.append("code_preflight_width")
    if (
        min(profile["left_quiet_modules"], profile["right_quiet_modules"])
        < params["minimum_quiet_modules"]
    ):
        reasons.append("code_preflight_quiet_zone")
    return reasons


def inspect_symbol(gray, record, parameters):
    quad = symbol_quad(record)
    u, positions, points, samples, valid = scan_image(gray, quad, parameters)
    rows = []
    for v, line, image_values, observed in zip(positions, points, samples, valid, strict=True):
        metrics = profile_metrics(u, line, image_values, observed)
        reasons = profile_reasons(metrics, parameters)
        rows.append(
            {"height_fraction": float(v), **metrics, "passed": not reasons, "reasons": reasons}
        )
    fraction = sum(row["passed"] for row in rows) / len(rows)
    fraction_passed = fraction + 1e-12 >= parameters["minimum_passing_scan_fraction"]
    run_limit = parameters["maximum_rejected_scan_run"]
    runs = []
    for passed, group in groupby(enumerate(rows), key=lambda item: item[1]["passed"]):
        if passed:
            continue
        indices = [index for index, _ in group]
        runs.append({"first_scan": indices[0], "scan_count": len(indices)})
    longest_run = max((run["scan_count"] for run in runs), default=0)
    run_passed = run_limit < 0 or longest_run <= run_limit
    if not run_passed:
        ends = [np.searchsorted(u, 0), np.searchsorted(u, 1, side="right") - 1]
        for run in runs:
            if run["scan_count"] > run_limit:
                first = run["first_scan"]
                for index in range(first, first + run["scan_count"]):
                    rows[index]["rejected_run_segment"] = points[index, ends].tolist()
    return {
        "text": record["text"],
        "corners": quad.tolist(),
        "scans": rows,
        "passing_scan_fraction": fraction,
        "scan_fraction_passed": fraction_passed,
        "longest_rejected_scan_run": longest_run,
        "rejected_scan_runs": runs,
        "scan_run_passed": run_passed,
        "passed": fraction_passed and run_passed,
    }


def quality_drawings(symbols):
    objects = []
    for symbol in symbols:
        color = ACCEPTED if symbol["passed"] else REJECTED
        corners = np.asarray(symbol["corners"])
        passed_count = sum(scan["passed"] for scan in symbol["scans"])
        text = f"Code 128  {passed_count}/{len(symbol['scans'])}  {symbol['text'][:48]}"
        objects.extend(
            (
                graphic_object("polyline", corners, color, closed=True),
                graphic_object("label", [corners.min(axis=0)], color, text=text),
            )
        )
        objects.extend(
            graphic_object("polyline", scan["rejected_run_segment"], REJECTED)
            for scan in symbol["scans"] if "rejected_run_segment" in scan
        )
    return tuple(objects)


class Code128Preflight(Block):
    """Measure the scan geometry and image contrast of decoded Code 128 symbols."""

    type_id, title, category = (
        "inspect.code128_preflight",
        "Code 128 quality preflight",
        "Inspection",
    )
    block_type, subtype = "Inspection", "Code reading"
    inputs = (Port("image"), Port("codes", "data"))
    outputs = (Port("report", "data"), Port("overlay", required=False))
    composes_result_image = True
    preview_safe = parallel_safe = process_inputs_readonly = True
    payload_reference = "image"
    defaults = {
        "target_prefix": "",
        "scanlines": 5,
        "margin_search_fraction": 0.25,
        "minimum_image_contrast": 0.40,
        "minimum_pixels_per_module": 2.0,
        "maximum_width_error_modules": 0.45,
        "minimum_quiet_modules": 10.0,
        "minimum_passing_scan_fraction": 0.8,
        "maximum_rejected_scan_run": -1,
        "draw_overlay": True,
    }
    parameter_ranges = {
        "scanlines": NumericRange(3, 21, whole=True, odd=True),
        "margin_search_fraction": NumericRange(0.05, 0.6),
        "minimum_image_contrast": NumericRange(0, 1),
        "minimum_pixels_per_module": NumericRange(0.25, 64),
        "maximum_width_error_modules": NumericRange(0, 2),
        "minimum_quiet_modules": NumericRange(0, 30),
        "minimum_passing_scan_fraction": NumericRange(0.01, 1),
        "maximum_rejected_scan_run": NumericRange(-1, 21, whole=True),
    }
    parameter_help = {
        "target_prefix": "Check only decoded text with this case-sensitive prefix, if supplied.",
        "scanlines": "Number of profiles across the center half of the symbol height.",
        "margin_search_fraction": "Search distance on each side, relative to the symbol width.",
        "minimum_image_contrast": "Image contrast, 90th minus 10th percentile on a 0..1 scale.",
        "minimum_pixels_per_module": "Minimum mean native camera samples per inferred module.",
        "maximum_width_error_modules": "95th-percentile width tolerance in inferred modules.",
        "minimum_quiet_modules": "Minimum observed light margin, in modules, on each side.",
        "minimum_passing_scan_fraction": "Required passing scan fraction per symbol.",
        "maximum_rejected_scan_run": "Maximum consecutive failed scanlines per symbol. "
        "-1 disables this judgment.",
        "draw_overlay": "Show symbol verdicts on a copy of the source image.",
    }
    input_help = {
        "image": "Unmodified 8-bit camera image in the decoder's coordinate frame.",
        "codes": "Decoded Code 128 records with text and ordered source corners.",
    }
    output_help = {
        "report": "Each symbol's scan measurements, margin bounds and inspection reasons.",
        "overlay": "Display copy with a verdict outline for each evaluated symbol.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        values = self.parameters if parameters is None else parameters
        prefix = values["target_prefix"]
        if not isinstance(prefix, str) or len(prefix) > 128:
            raise ValidationError("Use a text prefix of at most 128 characters", "target_prefix")
        if type(values["draw_overlay"]) is not bool:
            raise ValidationError("Draw overlay must be a checkbox value", "draw_overlay")

    def process(self, inputs):
        image, codes = checked_code_inputs(self, inputs)
        p = self.parameters
        gray = gray_image(image, (np.uint8,))
        symbols = [
            inspect_symbol(gray, code, p)
            for code in codes
            if code.get("symbology") == "Code128" and code["text"].startswith(p["target_prefix"])
        ]
        failures = {
            reason
            for s in symbols
            if not s["scan_fraction_passed"]
            for scan in s["scans"]
            for reason in scan["reasons"]
        }
        reasons = [
            {"code": code, "message": text} for code, text in _CAUSES.items() if code in failures
        ]
        excessive_runs = [
            s["longest_rejected_scan_run"] for s in symbols if not s["scan_run_passed"]
        ]
        if excessive_runs:
            reasons.append({
                "code": "code_preflight_rejected_scan_run",
                "message": f"{max(excessive_runs)} consecutive Code 128 scanlines failed "
                           f"(maximum {p['maximum_rejected_scan_run']:g})",
            })
        if not symbols:
            reasons.append(
                {
                    "code": "code_preflight_no_symbol",
                    "message": "No matching decoded Code 128 symbol",
                }
            )
        objects = quality_drawings(symbols) if p["draw_overlay"] or self.generate_graphics else ()
        overlay = NO_VALUE
        if p["draw_overlay"]:
            overlay = overlay_image(image)
            transform = np.eye(3)
            for obj in objects:
                draw_object(overlay, obj, transform)
        return Result(
            {
                "report": {
                    "model": "code128_preflight_v1",
                    "mode": "camera_image",
                    "symbols": symbols,
                    "passed": not reasons,
                },
                "overlay": overlay,
            },
            drawings={"Code 128 preflight": GraphicDrawing(objects)}
            if self.generate_graphics and objects
            else {},
            passed=not reasons,
            score=min((s["passing_scan_fraction"] for s in symbols), default=0.0),
            message=(
                f"{sum(s['passed'] for s in symbols)} of {len(symbols)} symbols passed preflight"
            ),
            fail_reasons=reasons,
        )
