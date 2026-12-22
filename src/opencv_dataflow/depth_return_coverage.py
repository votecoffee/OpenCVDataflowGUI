"""Inspect camera depth availability inside an expected image region."""

import cv2
import numpy as np

from .core import Port, Result
from .geometry3d_common import Tool3D
from .graphics_layers import GraphicDrawing, graphic_box
from .parameter_validation import NumericRange, ValidationError
from .raster_evaluation import MAX_EVALUATION_PIXELS
from .result_graphics import REJECTED
from .selection import selection_mask
from .tickets import ticket_key


def _largest_gap(mask, connectivity):
    _, _, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        mask, connectivity, cv2.CV_32S, cv2.CCL_SAUF,
    )
    x, y, w, h, area = map(int, stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])])
    return area, [x, y, w, h]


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
        Port("report", "data"),
    )
    defaults = {
        "minimum_coverage": 0.9,
        "maximum_missing_component_pixels": -1,
        "connectivity": "8",
    }
    parameter_choices = {"connectivity": ("4", "8")}
    parameter_ranges = {
        "minimum_coverage": NumericRange(0, 1),
        "maximum_missing_component_pixels": NumericRange(-1, MAX_EVALUATION_PIXELS, whole=True),
    }
    parameter_help = {
        "minimum_coverage": "Required fraction of selected pixels with usable depth.",
        "maximum_missing_component_pixels": (
            "Maximum area of one connected hole. -1 disables this limit."
        ),
        "connectivity": "4 joins edge neighbors. 8 also joins diagonal neighbors.",
    }
    input_help = {
        "depth": (
            "Single-channel depth. Nonpositive, nonfinite and raw uint16 65535 samples are missing."
        ),
        "mask": "Optional uint8 mask of pixels expected to return depth, including any holes.",
        "region": "Optional region on the depth grid. Intersects the mask when both are supplied.",
    }
    payload_reference = "depth"
    parallel_safe = preview_safe = process_inputs_readonly = True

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

        valid_count = int(np.count_nonzero(valid))
        missing_count = int(np.count_nonzero(missing))
        selected_count = valid_count + missing_count
        valid_mask = valid.astype(np.uint8) * 255
        missing_mask = missing.astype(np.uint8) * 255
        coverage = valid_count / selected_count if selected_count else None
        p = self.parameters
        connectivity = int(p["connectivity"])
        limit = int(p["maximum_missing_component_pixels"])
        area, bounds = _largest_gap(missing_mask, connectivity) if missing_count else (0, None)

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
        drawings = {}
        if bounds is not None and self.generate_graphics:
            drawings["Largest missing depth patch"] = GraphicDrawing(
                (graphic_box(*bounds, REJECTED),), source="depth",
            )
        message = "No pixels selected" if coverage is None else (
            f"{coverage:.1%} depth coverage, largest gap {area:,} px"
        )
        return Result(
            {
                "depth": depth,
                "valid_mask": valid_mask,
                "missing_mask": missing_mask,
                "report": report,
            },
            passed=not reasons, score=coverage, message=message, fail_reasons=reasons,
            drawings=drawings,
        )
