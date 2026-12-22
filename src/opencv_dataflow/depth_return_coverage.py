"""Inspect camera depth availability inside an expected image region."""

import numpy as np

from .core import Port, Result
from .geometry3d_common import Tool3D
from .graphics_layers import GraphicDrawing, graphic_box
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .raster_evaluation import MAX_EVALUATION_PIXELS, largest_component
from .result_graphics import REJECTED
from .selection import selection_mask
from .tickets import ticket_key


def _work_range(depth, valid, parameters, connectivity):
    units = getattr(depth, "units", parameters["input_units"])
    if units not in ("m", "mm"):
        raise ValidationError("Depth working distance requires units of m or mm", "input_units")
    units_per_meter = 1000 if units == "mm" else 1
    low = parameters["minimum_depth_m"] * units_per_meter
    high = parameters["maximum_depth_m"] * units_per_meter
    values = np.asarray(depth)
    if np.issubdtype(values.dtype, np.integer):
        scale = parameters["units_per_sample"]
        low = np.nextafter(low / scale, -np.inf)
        high = np.nextafter(high / scale, np.inf)
    near, far = valid & (values < low), valid & (values > high)
    near_count, far_count = int(np.count_nonzero(near)), int(np.count_nonzero(far))
    excluded = near | far
    mask = excluded.astype(np.uint8) * 255
    area, bounds = largest_component(mask, connectivity)
    limit = parameters["maximum_out_of_range_component_pixels"]
    return valid & ~excluded, mask, {
        "minimum_depth_m": parameters["minimum_depth_m"],
        "maximum_depth_m": parameters["maximum_depth_m"],
        "too_near_pixels": near_count,
        "too_far_pixels": far_count,
        "out_of_range_pixels": near_count + far_count,
        "largest_out_of_range_component_pixels": area,
        "largest_out_of_range_component_bounds": bounds,
        "maximum_out_of_range_component_pixels": limit,
    }


class CheckDepthCoverage(Tool3D):
    type_id = "3d.check_depth_coverage"
    title, subtype = "Check depth return coverage", "Depth and RGB-D"
    inputs = (
        Port("depth", "depth"),
        Port("mask", visual_type="region", required=False, required_when_connected=True),
        Port("region", "data", visual_type="region", required=False, required_when_connected=True),
    )
    outputs = (
        Port("depth", "depth"),
        Port("valid_mask", visual_type="region"),
        Port("missing_mask", visual_type="region"),
        Port("out_of_range_mask", visual_type="region", required=False),
        Port("report", "data"),
    )
    defaults = {
        "minimum_coverage": 0.9,
        "maximum_missing_component_pixels": -1,
        "connectivity": "8",
        "check_work_range": False,
        "minimum_depth_m": 0.0,
        "maximum_depth_m": 5.0,
        "input_units": "m",
        "units_per_sample": 0.001,
        "maximum_out_of_range_component_pixels": -1,
    }
    parameter_choices = {"connectivity": ("4", "8"), "input_units": ("m", "mm")}
    parameter_ranges = {
        "minimum_coverage": NumericRange(0, 1),
        "maximum_missing_component_pixels": NumericRange(-1, MAX_EVALUATION_PIXELS, whole=True),
        "minimum_depth_m": NumericRange(0, 100_000),
        "maximum_depth_m": NumericRange(0, 100_000),
        "units_per_sample": NumericRange(1e-9, 1000),
        "maximum_out_of_range_component_pixels": NumericRange(
            -1, MAX_EVALUATION_PIXELS, whole=True,
        ),
    }
    parameter_help = {
        "minimum_coverage": "Required fraction of selected pixels with usable depth.",
        "maximum_missing_component_pixels": (
            "Maximum area of one connected hole. -1 disables this limit."
        ),
        "connectivity": "4 joins edge neighbors. 8 also joins diagonal neighbors.",
        "check_work_range": "Count returns beyond the working distance as unusable.",
        "minimum_depth_m": "Nearest usable depth in meters, inclusive.",
        "maximum_depth_m": "Farthest usable depth in meters, inclusive.",
        "input_units": "Units used when the incoming depth does not declare its own units.",
        "units_per_sample": "Convert raw uint16 samples to the configured depth units.",
        "maximum_out_of_range_component_pixels": (
            "Maximum area of one connected patch outside the working distance. -1 disables."
        ),
    }
    input_help = {
        "depth": (
            "Single-channel depth. Nonpositive, nonfinite and raw uint16 65535 samples are missing."
        ),
        "mask": "Optional uint8 mask of pixels expected to return depth, including any holes.",
        "region": "Optional region on the depth grid. Intersects the mask when both are supplied.",
    }
    output_help = {
        "valid_mask": "Selected usable depth, including the working distance when enabled.",
        "missing_mask": "Selected invalid or absent depth samples.",
        "out_of_range_mask": "Selected returns outside the enabled working distance.",
    }
    payload_reference = "depth"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs.remove("out_of_range_mask")

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["check_work_range"]) is not bool:
            raise ValidationError("Check work range must be a checkbox value", "check_work_range")
        if p["check_work_range"] and p["minimum_depth_m"] > p["maximum_depth_m"]:
            raise ValidationError(
                "Minimum depth must not exceed maximum depth", "minimum_depth_m", "maximum_depth_m",
            )

    def process(self, inputs):
        depth = inputs["depth"]
        samples = np.asarray(depth)
        if (
            samples.ndim != 2
            or samples.dtype not in (np.uint16, np.float32, np.float64)
            or not 0 < samples.size <= MAX_EVALUATION_PIXELS
        ):
            raise ValidationError(
                "Depth must be a monochrome uint16 or float grid "
                f"of up to {MAX_EVALUATION_PIXELS:,} pixels"
            )

        tickets = {
            ticket_key(payload["ticket"])
            for payload in self.input_payloads.values()
            if payload.get("ticket") is not None
        }
        if len(tickets) > 1:
            raise ValidationError("Depth and selection must refer to the same ticket")

        usable = np.isfinite(samples) & (samples > 0)
        if samples.dtype == np.uint16:
            usable &= samples != 65535
        selection = selection_mask(inputs, depth)
        if selection is None:
            valid, missing = usable, ~usable
        else:
            selected = selection != 0
            valid, missing = selected & usable, selected & ~usable

        available_count = int(np.count_nonzero(valid))
        missing_count = int(np.count_nonzero(missing))
        selected_count = available_count + missing_count
        p = self.parameters
        connectivity = int(p["connectivity"])
        range_report, out_of_range_mask = None, NO_VALUE
        if p["check_work_range"]:
            valid, out_of_range_mask, range_report = _work_range(depth, valid, p, connectivity)
        valid_count = available_count - (range_report["out_of_range_pixels"] if range_report else 0)
        valid_mask = valid.astype(np.uint8) * 255
        missing_mask = missing.astype(np.uint8) * 255
        coverage = valid_count / selected_count if selected_count else None
        limit = int(p["maximum_missing_component_pixels"])
        area, bounds = largest_component(missing_mask, connectivity)

        reasons = []
        if coverage is None:
            reasons.append({
                "code": "depth_return_empty_selection", "message": "No pixels selected",
            })
        elif not valid_count or coverage < p["minimum_coverage"]:
            reasons.append({
                "code": "depth_return_coverage",
                "message": (
                    f"{coverage:.1%} return coverage, with {valid_count:,} usable pixels. "
                    f"Required at least {p['minimum_coverage']:.1%} and one usable pixel."
                ),
            })
        if limit >= 0 and area > limit:
            reasons.append({
                "code": "depth_return_contiguous_gap",
                "message": f"Largest missing patch is {area:,} px, above the {limit:,} px limit.",
            })

        if range_report is not None:
            range_area = range_report["largest_out_of_range_component_pixels"]
            range_limit = range_report["maximum_out_of_range_component_pixels"]
            if range_limit >= 0 and range_area > range_limit:
                reasons.append({
                    "code": "depth_return_contiguous_out_of_range",
                    "message": f"Out-of-range patch: {range_area:,} px, limit {range_limit:,} px.",
                })

        report = {
            "model": "depth_return_coverage_v1",
            "selected_pixels": selected_count,
            "valid_pixels": valid_count,
            "missing_pixels": missing_count,
            "coverage": coverage,
            "minimum_coverage": p["minimum_coverage"],
            "largest_missing_component_pixels": area,
            "largest_missing_component_bounds": bounds,
            "maximum_missing_component_pixels": limit,
            "connectivity": connectivity,
            "passed": not reasons,
        }
        if range_report is not None:
            range_report["available_pixels"] = available_count
            report["work_range"] = range_report

        drawings = {}
        if bounds is not None and self.generate_graphics:
            drawings["Largest missing depth patch"] = GraphicDrawing(
                (graphic_box(*bounds, REJECTED),), source="depth",
            )
        if (
            range_report is not None and self.generate_graphics
            and (range_bounds := range_report["largest_out_of_range_component_bounds"]) is not None
        ):
            drawings["Largest out-of-range depth patch"] = GraphicDrawing(
                (graphic_box(*range_bounds, (235, 166, 35)),), source="depth",
            )
        message = "No pixels selected" if coverage is None else (
            f"{coverage:.1%} depth coverage, largest gap {area:,} px"
        )
        return Result(
            {
                "depth": depth,
                "valid_mask": valid_mask,
                "missing_mask": missing_mask,
                "out_of_range_mask": out_of_range_mask,
                "report": report,
            },
            passed=not reasons, score=coverage, message=message, fail_reasons=reasons,
            drawings=drawings,
        )
