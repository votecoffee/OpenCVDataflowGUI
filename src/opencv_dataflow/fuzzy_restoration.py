"""OpenCV F-transform smoothing and bounded inpainting."""

import cv2
import numpy as np

from .core import Port, Result
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import metadata
from .processing import ImageTool, image_value
from .selection import selection_mask

_DEPTHS = (np.uint8, np.uint16, np.float32)
_CHANNELS = {"gray": 1, "bgr": 3, "rgb": 3, "bgra": 4, "rgba": 4}
_TAP_BUDGET = 140_000_000
_INPUTS = (
    Port("image"),
    Port("mask", required=False, required_when_connected=True),
    Port("region", "data", required=False, required_when_connected=True),
)


def _profile(values, field):
    try:
        weights = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError("Provide a list of fuzzy membership weights", field) from exc
    if (
        weights.ndim != 1
        or not 3 <= weights.size <= 129
        or weights.size % 2 == 0
        or not np.isfinite(weights).all()
        or weights.min() < 0
        or weights.max() > 1
    ):
        raise ValidationError("Use an odd list of 3 to 129 weights in [0, 1]", field)
    center = weights.size // 2
    if (
        weights[0] != 0
        or weights[-1] != 0
        or weights[center] != 1
        or not np.allclose(weights[1:center] + weights[center + 1 : -1], 1, atol=1e-6, rtol=0)
    ):
        raise ValidationError(
            "Use zero endpoints, a unit center and opposing overlaps that sum to one", field
        )
    return weights


def _native():
    api = getattr(cv2, "ft", None)
    if api is None or not hasattr(api, "FT02D_iteration"):
        raise ValidationError("Fuzzy restoration requires the OpenCV contrib fuzzy module")
    return api


def _signal(source, known=None):
    image = image_value(source, _DEPTHS)
    encoding = image_format(source)
    channels = image.shape[2] if image.ndim == 3 else 1
    if not image.size or channels != _CHANNELS.get(encoding):
        raise ValidationError("Use a nonempty uint8, uint16 or float32 gray or RGB/BGR image")
    if image.shape[0] * image.shape[1] > 8_400_000:
        raise ValidationError("Fuzzy restoration is limited to 8.4 million input pixels")
    if channels == 4 and metadata(source).get("alpha_representation", "straight") != "straight":
        raise ValidationError("Unassociate premultiplied alpha before fuzzy restoration")
    colors = image[..., :3] if image.ndim == 3 else image
    if known is not None:
        colors = np.where(known[..., None] if colors.ndim == 3 else known, colors, 0)
    scale = max(1.0, float(np.abs(colors).max())) if colors.dtype == np.float32 else 1.0
    return image, encoding, np.ascontiguousarray(colors, dtype=np.float32) / scale, scale


def _padding_and_work(signal, radius_x, radius_y):
    h, w = signal.shape[:2]
    bottom, right = (-h) % radius_y, (-w) % radius_x
    channels = signal.shape[2] if signal.ndim == 3 else 1
    updates = ((h + bottom) // radius_y + 1) * ((w + right) // radius_x + 1)
    work = updates * (2 * radius_x + 1) * (2 * radius_y + 1) * channels
    return bottom, right, work


def _extend(image, bottom, right):
    # Complete the last interval of the fuzzy grid on the right and bottom.
    return cv2.copyMakeBorder(image, 0, bottom, 0, right, cv2.BORDER_REPLICATE)


def _publish(image, encoding, signal, scale, selection):
    if signal.shape[:2] != image.shape[:2] or not np.isfinite(signal).all():
        raise ValidationError("Fuzzy restoration returned invalid samples")
    measured = signal
    if image.dtype.kind == "u":
        measured = np.rint(measured).clip(0, np.iinfo(image.dtype).max)
    elif scale != 1:
        peak = float(np.finfo(np.float32).max)
        measured = (measured.astype(np.float64) * scale).clip(-peak, peak)
    output = image.copy()
    target = output[..., :3] if output.ndim == 3 else output
    if selection is None:
        target[:] = measured
    else:
        target[selection] = measured[selection]
    return ImageArray(output, encoding)


class FuzzyFilter(ImageTool):
    type_id, title, subtype = "cv.fuzzy_filter", "Fuzzy image smoothing", "Filters"
    description = "Smooth intensity using the OpenCV F-transform and a separable membership kernel."
    inputs = _INPUTS
    defaults = {
        "kernel": "linear",
        "radius": 3,
        "horizontal_weights": [0.0, 0.5, 1.0, 0.5, 0.0],
        "vertical_weights": [0.0, 0.5, 1.0, 0.5, 0.0],
    }
    parameter_choices = {"kernel": ("linear", "custom")}
    parameter_ranges = {"radius": NumericRange(1, 64, whole=True)}
    parameter_help = {
        "kernel": "Native triangular kernel or separate horizontal and vertical weight profiles.",
        "radius": "Linear half-width in pixels. One is an identity operation.",
        "horizontal_weights": "Custom horizontal membership weights. Zero ends and a unit center.",
        "vertical_weights": "Custom vertical weights. Overlapping weights must sum to one.",
    }
    input_help = {
        "image": "uint8, uint16 or float32 intensity or color. Straight alpha is preserved.",
        "mask": "Replace nonzero output pixels. Nearby unselected samples still contribute.",
        "region": "Limit output writes to this region and any connected mask.",
    }
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["kernel"] == "custom":
            for field in ("horizontal_weights", "vertical_weights"):
                _profile(p[field], field)

    def process(self, inputs):
        source = inputs["image"]
        image, encoding, signal, scale = _signal(source)
        mask = selection_mask(inputs, source)
        selected = None if mask is None else mask != 0
        if selected is not None and not selected.any():
            return Result({"image": ImageArray(image.copy(), encoding)}, message="Empty selection")
        api = _native()
        p = self.parameters
        channels = signal.shape[2] if signal.ndim == 3 else 1
        if p["kernel"] == "linear":
            rx = ry = int(p["radius"])
            kernel = api.createKernel(api.LINEAR, rx, channels)
        else:
            a = _profile(p["horizontal_weights"], "horizontal_weights")
            b = _profile(p["vertical_weights"], "vertical_weights")
            rx, ry = a.size // 2, b.size // 2
            kernel = api.createKernel1(a[None, :], b[:, None], channels)
        if rx == ry == 1:
            return Result({"image": ImageArray(image.copy(), encoding)})
        bottom, right, cost = _padding_and_work(signal, rx, ry)
        if cost > _TAP_BUDGET:
            raise ValidationError("Crop the image to fit the fuzzy smoothing work budget")
        if rx == 1 or ry == 1:
            # FT02D_process visits one unsupported cell outside any radius-one axis.
            # FT02D_iteration skips that cell and leaves the image contributions intact.
            expanded = _extend(signal, bottom, right)
            known = np.ones(expanded.shape[:2], np.uint8)
            _, filtered, _ = api.FT02D_iteration(expanded, kernel, known, False)
        else:
            filtered = api.filter(_extend(signal, bottom, right), kernel)
        h, w = image.shape[:2]
        return Result({"image": _publish(image, encoding, filtered[:h, :w], scale, selected)})


class FuzzyInpaint(ImageTool):
    type_id, title, subtype = "cv.fuzzy_inpaint", "Fuzzy inpainting", "Filters"
    description = "Repair selected pixels with fuzzy transforms and a bounded radius search."
    inputs = _INPUTS
    outputs = (
        Port("image"),
        Port("repair_mask", visual_type="mask"),
        Port("report", "data"),
        Port("support_mask", visual_type="mask"),
        Port("unsupported_mask", visual_type="mask"),
        Port("repair_pass"),
        Port("complete", "boolean"),
    )
    defaults = {
        "algorithm": "iterative",
        "radius": 2,
        "maximum_radius": 16,
        "incomplete_policy": "error",
    }
    parameter_choices = {
        "algorithm": ("one_step", "multi_step", "iterative"),
        "incomplete_policy": ("error", "emit_partial"),
    }
    parameter_ranges = {
        "radius": NumericRange(1, 64, whole=True),
        "maximum_radius": NumericRange(1, 64, whole=True),
    }
    parameter_help = {
        "algorithm": "One step uses one linear radius. Multi-step searches for full support. "
        "Iterative also reuses completed estimates.",
        "radius": "Starting radius of the triangular membership kernel in pixels.",
        "maximum_radius": "Inclusive upper radius for the adaptive methods.",
        "incomplete_policy": "Report an error, or emit supported repairs with a failed result.",
    }
    input_help = {
        "image": "uint8, uint16 or float32 intensity or color. Straight alpha is preserved.",
        "mask": "Nonzero pixels are missing. The rest are measured context.",
        "region": "Limit writes to this area. Missing samples outside it remain unsupported.",
    }
    output_help = {
        "repair_mask": "Synthesized pixels on the source grid.",
        "support_mask": "Known input pixels plus successfully synthesized pixels.",
        "unsupported_mask": "Missing pixels still unsupported, including holes outside the region.",
        "repair_pass": "One-based pass that produced each repair. Other pixels are zero.",
        "report": "Requested, repaired and unresolved counts, pass history, and stopping reason.",
        "complete": "True when every requested repair has support.",
    }
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs = [
            "image",
            "repair_mask",
            "report",
            "support_mask",
            "unsupported_mask",
        ]

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["algorithm"] != "one_step" and int(p["radius"]) > int(p["maximum_radius"]):
            raise ValidationError(
                "Maximum radius must be at least the start radius", "radius", "maximum_radius"
            )

    def _reconstruct(self, signal, known, requested, repair_pass, report):
        p, api = self.parameters, _native()
        method = p["algorithm"]
        first = int(p["radius"])
        last = first if method == "one_step" else int(p["maximum_radius"])
        if last < 2:
            raise ValidationError("Radius one has no neighboring support for inpainting", "radius")
        channels = signal.shape[2] if signal.ndim == 3 else 1
        h, w = signal.shape[:2]
        work_mask = known.astype(np.uint8)
        cost = repaired = 0
        estimates = signal
        trace = report["pass_history"]
        report["stop_reason"] = "one_step" if method == "one_step" else "maximum_radius"
        for radius in range(max(first, 2), last + 1):
            if self._cancelled():
                raise InterruptedError("Fuzzy restoration cancelled")
            bottom, right, work = _padding_and_work(signal, radius, radius)
            if cost + work > _TAP_BUDGET:
                report["stop_reason"] = "work_budget"
                break
            cost += work
            extended = _extend(signal, bottom, right)
            mask = _extend(work_mask, bottom, right)
            kernel = api.createKernel(api.LINEAR, radius, channels)
            missing, result, coverage = api.FT02D_iteration(extended, kernel, mask, False)
            if (
                type(missing) is not int
                or missing < 0
                or result is None
                or result.shape != extended.shape
                or result.dtype != np.float32
                or coverage is None
                or coverage.shape != mask.shape
                or coverage.dtype != np.uint8
            ):
                raise ValidationError("OpenCV returned invalid fuzzy estimates or support")
            output = result[:h, :w]
            available = requested & (coverage[:h, :w] != 0)
            if not np.isfinite(output[available]).all():
                raise ValidationError("OpenCV returned nonfinite supported estimates")
            step = len(trace) + 1
            if method == "iterative":
                available &= repair_pass == 0
                added = int(np.count_nonzero(available))
                signal[available] = output[available]
                work_mask[available] = 1
                repair_pass[available] = step
                proposed = repaired + added
            else:
                proposed = int(np.count_nonzero(available))
                if proposed > repaired:
                    estimates = output
                    repair_pass.fill(0)
                    repair_pass[available] = step
            if proposed > repaired:
                repaired = proposed
                report["used_radius"] = radius
            trace.append(
                {
                    "radius": radius,
                    "supported_requested_pixels": proposed,
                    "retained_repairs": repaired,
                    "undefined_components": missing,
                }
            )
            if repaired == report["requested_pixels"]:
                report["stop_reason"] = "complete"
                break
        return estimates

    def process(self, inputs):
        source = inputs["image"]
        mask = selection_mask(inputs, source)
        if mask is None:
            raise ValidationError("Connect a mask or region to repair")
        requested = mask != 0
        known = inputs.get("mask", mask) == 0
        image, encoding, signal, scale = _signal(source, known)
        count = int(np.count_nonzero(requested))
        report = {
            "algorithm": self.parameters["algorithm"],
            "requested_pixels": count,
            "used_radius": None,
            "stop_reason": "empty_selection",
            "pass_history": [],
        }
        repair_pass = np.zeros(mask.shape, np.uint8)
        if count:
            if known.any():
                signal = self._reconstruct(signal, known, requested, repair_pass, report)
            else:
                report["stop_reason"] = "no_known_pixels"

        repaired = repair_pass != 0
        supported = known | repaired
        repaired_count = int(np.count_nonzero(repaired))
        remaining = count - repaired_count
        complete = remaining == 0
        if not complete and self.parameters["incomplete_policy"] == "error":
            message, field = {
                "no_known_pixels": (
                    "Fuzzy repair requires known pixels outside the selection",
                    "mask",
                ),
                "work_budget": (
                    "Crop the image or reduce the adaptive radius budget",
                    "maximum_radius",
                ),
                "one_step": ("One-step support is incomplete. Increase the radius.", "radius"),
                "maximum_radius": (
                    "Fuzzy repair still lacks support at the maximum radius",
                    "maximum_radius",
                ),
            }[report["stop_reason"]]
            raise ValidationError(message, field)
        report.update(
            complete=complete,
            passes=len(report["pass_history"]),
            repaired_pixels=repaired_count,
            unresolved_requested_pixels=remaining,
            unsupported_pixels=int(np.count_nonzero(~supported)),
        )
        masks = {"repair_mask": repaired, "support_mask": supported, "unsupported_mask": ~supported}
        output = (
            _publish(image, encoding, signal, scale, repaired)
            if repaired_count
            else ImageArray(image.copy(), encoding)
        )
        message = f"Repaired {repaired_count:,}/{count:,} selected pixels"
        if not complete:
            message += f" · {remaining:,} unsupported"
        return Result(
            {
                "image": output,
                **{
                    key: ImageArray(value.astype(np.uint8) * 255, "gray")
                    for key, value in masks.items()
                },
                "repair_pass": ImageArray(repair_pass, "gray"),
                "complete": complete,
                "report": report,
            },
            passed=complete,
            score=repaired_count / count if count else 1.0,
            message=message,
            fail_reasons=[]
            if complete
            else [{"code": "fuzzy_support_incomplete", "message": message}],
        )
