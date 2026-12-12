"""Verify a named CCM revision on a separate chart capture."""

import cv2
import numpy as np

from .alpha_composition import srgb_to_linear
from .calibration_revisions import color_revision
from .classifier_common import model_revision
from .color_calibration import (
    CHARTS,
    color_capture_sha256,
    corrected_pixels,
    correction_source,
    load_ccm,
    patch_ids,
    typed_reference,
)
from .color_measurement import delta_e_2000
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_object
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .result_graphics import ACCEPTED, REJECTED
from .tickets import ticket_key

MAX_PIXELS = 4_194_304
_D65 = np.array([0.95047, 1.0, 1.08883])
_D50 = np.array([0.96422, 1.0, 0.82521])
_BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ]
)
_D50_TO_D65 = np.linalg.solve(
    _BRADFORD, (_BRADFORD @ _D65 / (_BRADFORD @ _D50))[:, None] * _BRADFORD
)


def rgb_matrix(primaries):
    xy = np.asarray(primaries)
    basis = np.column_stack((xy, 1 - xy.sum(axis=1))).T
    return basis * np.linalg.solve(basis, _D65)


_RGB_TO_XYZ = {
    "srgb": rgb_matrix([(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)]),
    "adobe_rgb": rgb_matrix([(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)]),
    "rec2020": rgb_matrix([(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)]),
}


def xyz_lab_d65(xyz):
    values = xyz / _D65
    delta = 6 / 29
    f = np.where(values > delta**3, np.cbrt(values), values / (3 * delta**2) + 4 / 29)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


def reference_lab_d65(values, encoding):
    if encoding == "lab_d65_2":
        return values
    if encoding == "lab_d50_2":
        luma = (values[:, 0] + 16) / 116
        f = np.column_stack((luma + values[:, 1] / 500, luma, luma - values[:, 2] / 200))
        delta = 6 / 29
        xyz_d50 = np.where(f > delta, f**3, 3 * delta**2 * (f - 4 / 29)) * _D50
        return xyz_lab_d65(xyz_d50 @ _D50_TO_D65.T)
    if encoding == "srgb":
        values = srgb_to_linear(values)
    elif encoding == "adobe_rgb":
        values = values**2.2  # Match OpenCV's Adobe RGB transfer function.
    elif encoding == "rec2020":
        alpha = 1.09929682680944
        values = np.where(
            values < 4.5 * 0.018053968510807,
            values / 4.5,
            ((values + alpha - 1) / alpha) ** (1 / 0.45),
        )
    space = encoding.removeprefix("linear_")
    return xyz_lab_d65(values @ _RGB_TO_XYZ[space].T)


def chart_geometry(record, index, size, inset):
    items = record.get("items")
    if record.get("model") != "detected_color_charts_v1" or not isinstance(items, list):
        raise ValidationError("Connect chart detections from this capture", "charts")
    if not 0 <= index < len(items):
        raise ValidationError("The selected chart was not detected", "chart_index")
    item = items[index]
    chart = item.get("chart") if isinstance(item, dict) else None
    if chart not in CHARTS:
        raise ValidationError("The detected chart type is unsupported", "charts")
    count = CHARTS[chart][2]
    raw = item.get("patch_corners")
    if not isinstance(raw, list) or len(raw) != count:
        raise ValidationError("Chart detection must supply one polygon per patch", "charts")
    quads = np.asarray(raw, np.float64)
    if quads.shape != (count, 4, 2) or not np.isfinite(quads).all():
        raise ValidationError("Chart patch polygons must contain four finite coordinates", "charts")
    center = quads.mean(axis=1, keepdims=True)
    zones = center + (quads - center) * inset
    for quad, zone in zip(quads, zones, strict=True):
        if np.any(quad < 0) or np.any(quad >= size):
            yield None, "outside_capture"
            continue
        contour = np.rint(zone).astype(np.int32)
        if np.any(contour >= size) or not cv2.isContourConvex(contour):
            yield None, "invalid_patch_geometry"
            continue
        yield contour, None


def patch_measure(samples):
    linear = srgb_to_linear(samples).mean(axis=0)
    return xyz_lab_d65(linear @ _RGB_TO_XYZ["srgb"].T)


class VerifyColorCorrection(Block):
    type_id, title = "calibration.verify_ccm", "Verify saved color correction"
    category = block_type = "Calibration"
    subtype = "Color"
    description = "Measure before-and-after patch errors against a named CCM revision."
    inputs = (
        Port("image"),
        Port("charts", "data"),
        Port("profile", "data"),
        Port("reference", "data"),
    )
    outputs = (
        Port("image"),
        Port("report", "data"),
        Port("mean_delta_e00", "number", required=False),
        Port("pass", "boolean"),
    )
    payload_reference = "image"
    preview_safe = process_inputs_readonly = True
    defaults = {
        "chart_index": 0,
        "patch_fraction": 0.6,
        "exclude_patch_ids": [],
        "maximum_input_clip_fraction": 0.05,
        "minimum_patch_pixels": 16,
        "minimum_patches": 12,
        "maximum_mean_delta_e00": 2.0,
        "maximum_patch_delta_e00": 4.0,
        "minimum_mean_improvement": 0.0,
    }
    parameter_ranges = {
        "chart_index": NumericRange(0, 15, whole=True),
        "patch_fraction": NumericRange(0.05, 1),
        "maximum_input_clip_fraction": NumericRange(0, 1),
        "minimum_patch_pixels": NumericRange(1, 65536, whole=True),
        "minimum_patches": NumericRange(1, 140, whole=True),
        "maximum_mean_delta_e00": NumericRange(0, 200),
        "maximum_patch_delta_e00": NumericRange(0, 200),
        "minimum_mean_improvement": NumericRange(-200, 200),
    }
    parameter_help = {
        "patch_fraction": "Center fraction of each detected patch's width and height.",
        "exclude_patch_ids": "Optional list of patch IDs skipped for known defects.",
        "maximum_input_clip_fraction": "Exclude patches with too many clipped input pixels.",
        "minimum_patch_pixels": "Fewest source pixels that can be used for one patch.",
        "minimum_patches": "Fewest included patches required for verification.",
        "maximum_mean_delta_e00": "Inclusive limit for the mean corrected error.",
        "maximum_patch_delta_e00": "Inclusive limit for every included corrected patch.",
        "minimum_mean_improvement": "Inclusive minimum mean before-minus-after error.",
    }
    input_help = {
        "image": "Original verification capture, in the same encoding used to detect the chart.",
        "charts": "Detected chart polygons bound to the same source image.",
        "profile": "Named, checksum-verified color profile from Load calibration profile.",
        "reference": "Measured reference with exactly the chart's numbered patch IDs.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        ids = p["exclude_patch_ids"]
        if not isinstance(ids, list) or len(ids) > 140:
            raise ValidationError("Use a list of chart patch IDs", "exclude_patch_ids")
        patch_ids(ids, len(ids))

    def process(self, inputs):
        p = self.parameters
        source = inputs["image"]
        image, encoding = correction_source(source)
        height, width = image.shape[:2]
        if not image.size or height * width > MAX_PIXELS or max(height, width) > 8192:
            raise ValidationError("Color chart verification requires up to 4,194,304 pixels")
        profile = inputs["profile"]
        if not isinstance(profile, dict) or profile.get("model") != "color_correction_v1":
            raise ValidationError("Connect a saved color correction revision", "profile")
        revision = color_revision(profile)
        if revision is None:
            raise ValidationError(
                "Load the color correction profile by its name and revision", "profile"
            )
        capture = color_capture_sha256(source)
        charts = inputs["charts"]
        if not isinstance(charts, dict) or charts.get("capture_sha256") != capture:
            raise ValidationError("Chart detections belong to a different capture", "charts")
        training_capture = profile.get("fit_capture_sha256")
        if training_capture == capture:
            raise ValidationError("Verification capture is the same image used to fit this profile")
        image_payload = self.input_payloads["image"]
        chart_payload = self.input_payloads["charts"]
        require_same_frame(
            (source, ValuePacket(None, chart_payload)), message="Chart detections use another grid"
        )
        if (
            "ticket" in image_payload
            and "ticket" in chart_payload
            and (ticket_key(image_payload["ticket"]) != ticket_key(chart_payload["ticket"]))
        ):
            raise ValidationError("Chart detections belong to another capture ticket", "charts")

        size = [width, height]
        zones = list(chart_geometry(charts, int(p["chart_index"]), size, p["patch_fraction"]))
        ids = [str(i + 1) for i in range(len(zones))]
        space, measured, reference_ids = typed_reference(inputs["reference"])
        if set(reference_ids) != set(ids):
            raise ValidationError(
                "Reference IDs must exactly match the selected chart", "reference"
            )
        excluded = set(p["exclude_patch_ids"])
        if not excluded.issubset(ids):
            raise ValidationError(
                "Excluded patch IDs must belong to the selected chart", "exclude_patch_ids"
            )
        indices = {item: index for index, item in enumerate(reference_ids)}
        ordered = measured[[indices[patch] for patch in ids]]
        target = reference_lab_d65(ordered, space)
        profile_model = load_ccm(profile)
        corrected = corrected_pixels(profile_model, image, encoding)
        report, drawings = self.compare(image, corrected, encoding, ids, zones, target, excluded)
        report.update(
            profile=revision,
            reference={
                "encoding": space,
                "sha256": model_revision(
                    {"encoding": space, "patch_ids": ids, "values": ordered.tolist()}
                ),
            },
            capture_sha256=capture,
            fit_capture_sha256=training_capture,
            distinct_recorded_capture=True if training_capture is not None else None,
        )
        metrics, reasons = self.judge(report["patches"])
        report.update(metrics, passed=not reasons)
        mean_error = metrics["mean_after_delta_e00"]
        message = f"{metrics['used_patches']}/{len(ids)} patches verified"
        if mean_error is not None:
            message += f" · ΔE00 {metrics['mean_before_delta_e00']:.3g} → {mean_error:.3g}"
        return Result(
            {
                "image": ImageArray(corrected, encoding),
                "report": report,
                "mean_delta_e00": NO_VALUE if mean_error is None else mean_error,
                "pass": not reasons,
            },
            passed=not reasons,
            message=message,
            fail_reasons=reasons,
            event_data={"color_profile": revision, "mean_delta_e00": mean_error},
            drawings={"Patch verification": GraphicDrawing(tuple(drawings), from_output=True)}
            if drawings
            else {},
        )

    def compare(self, image, corrected, encoding, ids, zones, target, excluded):
        p = self.parameters
        scale = 1 if image.dtype.kind == "f" else np.iinfo(image.dtype).max
        order = slice(0, 3) if encoding.startswith("rgb") else slice(2, None, -1)
        rows, drawings = [], []
        remaining_work = 3 * image.shape[0] * image.shape[1]
        for patch, (zone, error), lab in zip(ids, zones, target, strict=True):
            row = {"patch_id": patch, "reference_lab_d65": lab.tolist()}
            reason = "manually_excluded" if patch in excluded else error
            if reason is None:
                x, y, w, h = cv2.boundingRect(zone)
                remaining_work -= w * h
                if remaining_work < 0:
                    raise ValidationError("Patch overlap exceeds the verification sampling budget")
                mask = np.zeros((h, w), np.uint8)
                cv2.fillConvexPoly(mask, (zone - [x, y]).astype(np.int32), 1)
                keep = mask != 0
                count = int(mask.sum())
                row["pixels"] = count
                if count < p["minimum_patch_pixels"]:
                    reason = "too_few_pixels"
                else:
                    before = (
                        np.asarray(image[y : y + h, x : x + w, :3][keep, order], np.float64) / scale
                    )
                    after = (
                        np.asarray(corrected[y : y + h, x : x + w, :3][keep, order], np.float64)
                        / scale
                    )
                    raw_clip = float(np.mean(np.any((before <= 0) | (before >= 1), axis=1)))
                    corrected_clip = float(np.mean(np.any((after <= 0) | (after >= 1), axis=1)))
                    row.update(input_clip_fraction=raw_clip, corrected_clip_fraction=corrected_clip)
                    if raw_clip > p["maximum_input_clip_fraction"]:
                        reason = "input_clipped"
                    else:
                        weights = (1, 1, 1)
                        d0 = delta_e_2000(lab, patch_measure(before), weights)
                        d1 = delta_e_2000(lab, patch_measure(after), weights)
                        row.update(before_delta_e00=d0, after_delta_e00=d1, improvement=d0 - d1)
            row["exclusion"] = reason
            rows.append(row)
            if self.generate_graphics and zone is not None:
                color = (
                    (170, 170, 170)
                    if reason
                    else (
                        ACCEPTED
                        if row["after_delta_e00"] <= p["maximum_patch_delta_e00"]
                        else REJECTED
                    )
                )
                drawings.append(graphic_object("polyline", zone, color, closed=True, thickness=2))
        return {"patches": rows}, drawings

    def judge(self, rows):
        p = self.parameters
        valid = [row for row in rows if row["exclusion"] is None]
        metrics = {
            "used_patches": len(valid),
            "excluded_patches": len(rows) - len(valid),
            "mean_before_delta_e00": None,
            "mean_after_delta_e00": None,
            "max_after_delta_e00": None,
            "mean_improvement": None,
            "thresholds": {
                key: p[key]
                for key in (
                    "minimum_patches",
                    "maximum_mean_delta_e00",
                    "maximum_patch_delta_e00",
                    "minimum_mean_improvement",
                )
            },
        }
        reasons = []
        if len(valid) < p["minimum_patches"]:
            reasons.append("too_few_color_verification_patches")
        if valid:
            before = float(np.mean([row["before_delta_e00"] for row in valid]))
            after = float(np.mean([row["after_delta_e00"] for row in valid]))
            peak = max(row["after_delta_e00"] for row in valid)
            metrics.update(
                mean_before_delta_e00=before,
                mean_after_delta_e00=after,
                max_after_delta_e00=peak,
                mean_improvement=before - after,
            )
            if after > p["maximum_mean_delta_e00"]:
                reasons.append("mean_color_error_above_limit")
            if peak > p["maximum_patch_delta_e00"]:
                reasons.append("patch_color_error_above_limit")
            if before - after < p["minimum_mean_improvement"]:
                reasons.append("color_improvement_below_limit")
        return metrics, reasons
