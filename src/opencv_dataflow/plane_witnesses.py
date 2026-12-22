"""Qualify named floor witnesses from a signed residual depth grid."""

import numpy as np

from .core import Port, Result
from .geometry3d_common import Tool3D
from .graphics_layers import GraphicDrawing, graphic_box, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import require_same_frame
from .result_graphics import ACCEPTED, REJECTED
from .tickets import ticket_key

_MAX_PIXELS = 4_194_304
_MAX_WITNESSES = 32


class VerifyPlaneWitnesses(Tool3D):
    type_id, title = "3d.verify_plane_witnesses", "Verify depth plane witnesses"
    subtype = "Depth and RGB-D"
    inputs = (
        Port("residual"),
        Port("witnesses", visual_type="region"),
        Port("valid_mask", required=False, required_when_connected=True, visual_type="region"),
    )
    outputs = (
        Port("report", "data"),
        Port("outlier_mask", visual_type="region"),
        Port("unobserved_mask", visual_type="region"),
    )
    defaults = {
        "input_units": "m",
        "alignment": "same_frame",
        "minimum_coverage": 0.95,
        "minimum_samples": 30,
        "maximum_absolute_median_mm": 3.0,
        "maximum_p95_mm": 4.0,
    }
    parameter_choices = {
        "input_units": ("m", "mm"),
        "alignment": ("same_frame", "pixel_grid"),
    }
    parameter_ranges = {
        "minimum_coverage": NumericRange(0, 1),
        "minimum_samples": NumericRange(1, _MAX_PIXELS, whole=True),
        "maximum_absolute_median_mm": NumericRange(-1),
        "maximum_p95_mm": NumericRange(-1),
    }
    parameter_help = {
        "input_units": "Units of the signed residual input. Reports use millimeters.",
        "alignment": "Require matching known frames, or compare registered grids by pixel index.",
        "minimum_coverage": "Minimum valid fraction within each witness.",
        "minimum_samples": "Minimum valid residual count within each witness.",
        "maximum_absolute_median_mm": "Maximum absolute signed median. "
        "Negative disables the check.",
        "maximum_p95_mm": "Maximum 95th percentile of absolute residuals. "
        "Negative disables this check.",
    }
    input_help = {
        "residual": "Signed float plane distances in the original depth pixel grid.",
        "witnesses": "Integer label image taught independently of runtime validity. "
        "Each positive ID is one witness. Zero is excluded.",
        "valid_mask": "Optional uint8 validity mask. Zero marks unavailable evidence.",
    }
    output_help = {
        "report": "Coverage and signed residual statistics for each label.",
        "outlier_mask": "Observed witness pixels above the absolute residual limit.",
        "unobserved_mask": "Expected witness pixels without usable residuals.",
    }
    payload_reference = "residual"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def process(self, inputs):
        residual, labels = inputs["residual"], inputs["witnesses"]
        if (
            residual.ndim != 2 or residual.dtype not in (np.float32, np.float64)
            or not 0 < residual.size <= _MAX_PIXELS
        ):
            raise ValidationError(
                f"Use a float32/float64 plane grid of up to {_MAX_PIXELS:,} pixels"
            )
        if labels.shape != residual.shape or labels.dtype not in (np.uint8, np.uint16, np.int32):
            raise ValidationError(
                "Witnesses must be a matching uint8, uint16 or int32 label image"
            )
        ids = np.unique(labels)
        witness_ids = ids[ids > 0]
        if ids[0] < 0 or ids[-1] > 65535 or not 1 <= len(witness_ids) <= _MAX_WITNESSES:
            raise ValidationError(f"Provide 1–{_MAX_WITNESSES} witness IDs from 1 to 65535")

        valid_mask = inputs.get("valid_mask")
        if valid_mask is not None and (
            valid_mask.shape != residual.shape or valid_mask.dtype != np.uint8
        ):
            raise ValidationError("Valid mask must use matching uint8 monochrome pixels")
        p = self.parameters
        if p["alignment"] == "same_frame":
            try:
                require_same_frame(
                    inputs.values(), message="Plane witness inputs must share a grid",
                )
            except ValueError as error:
                raise ValidationError(str(error)) from error
        tickets = {
            ticket_key(payload["ticket"])
            for payload in self.input_payloads.values() if payload.get("ticket") is not None
        }
        if len(tickets) > 1:
            raise ValidationError("Plane witness inputs must refer to one ticket")

        valid = np.isfinite(residual)
        if valid_mask is not None:
            valid &= valid_mask != 0
        mm = 1000.0 if p["input_units"] == "m" else 1.0
        median_limit, p95_limit = p["maximum_absolute_median_mm"], p["maximum_p95_mm"]
        # Keep threshold equality inclusive when a float32 distance is converted to mm.
        roundoff = 1 + 4 * float(np.finfo(residual.dtype).eps)
        median_bound, p95_bound = median_limit * roundoff, p95_limit * roundoff
        outliers = np.zeros(residual.shape, np.uint8)
        if 0 <= p95_bound / mm <= float(np.finfo(residual.dtype).max):
            outliers[(labels != 0) & valid & (np.abs(residual) > p95_bound / mm)] = 255
        unobserved = np.uint8((labels != 0) & ~valid) * 255
        rows, graphics = [], []
        failures_by_code = {}
        for witness_id in map(int, witness_ids):
            selected = labels == witness_id
            observed = selected & valid
            total = int(np.count_nonzero(selected))
            usable = int(np.count_nonzero(observed))
            coverage = usable / total
            median, p95 = None, None
            failures = []
            if usable < p["minimum_samples"] or coverage < p["minimum_coverage"]:
                failures.append("plane_witness_insufficient_coverage")
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    values = residual[observed].astype(np.float64) * mm
                    median = float(np.median(values))
                    p95 = float(np.percentile(np.abs(values), 95))
                if not np.isfinite([median, p95]).all():
                    raise ValidationError("Cannot represent witness distances in millimeters")
                if median_limit >= 0 and abs(median) > median_bound:
                    failures.append("plane_witness_bias")
                if p95_limit >= 0 and p95 > p95_bound:
                    failures.append("plane_witness_p95")

            rows.append({
                "id": witness_id, "selected_pixels": total, "valid_pixels": usable,
                "coverage": coverage, "median_mm": median, "p95_absolute_mm": p95,
                "passed": not failures, "reasons": failures,
            })
            for code in failures:
                failures_by_code.setdefault(code, []).append(str(witness_id))
            if self.generate_graphics:
                yy, xx = np.nonzero(selected)
                x, y = int(xx.min()), int(yy.min())
                width, height = int(xx.max()) - x + 1, int(yy.max()) - y + 1
                color = REJECTED if failures else ACCEPTED
                status = "unavailable" if median is None else f"P95 {p95:.2f} mm"
                graphics.extend((
                    graphic_box(x, y, width, height, color),
                    graphic_object("label", ((x, y),), color, text=f"{witness_id}: {status}"),
                ))

        descriptions = {
            "plane_witness_insufficient_coverage": "Insufficient depth evidence",
            "plane_witness_bias": "Signed median exceeds the limit",
            "plane_witness_p95": "Absolute P95 exceeds the limit",
        }
        reasons = [
            {"code": code, "message": f"{descriptions[code]} in witnesses " + ", ".join(ids)}
            for code, ids in failures_by_code.items()
        ]
        passing = sum(row["passed"] for row in rows)
        report = {
            "model": "plane_witness_review_v1", "units": "mm",
            "minimum_coverage": p["minimum_coverage"], "minimum_samples": p["minimum_samples"],
            "maximum_absolute_median_mm": median_limit, "maximum_p95_mm": p95_limit,
            "witnesses": rows, "passed": not reasons,
        }
        return Result(
            {"report": report, "outlier_mask": outliers, "unobserved_mask": unobserved},
            passed=not reasons, score=passing / len(rows),
            message=f"{passing}/{len(rows)} plane witnesses pass",
            fail_reasons=reasons,
            drawings={"Floor witnesses": GraphicDrawing(tuple(graphics), source="residual")}
            if graphics else {},
        )
