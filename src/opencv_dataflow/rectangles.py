"""Find near-right-angle quadrilaterals across channel and threshold passes."""

import cv2
import numpy as np

from .core import Block, Port, Result
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .images import format_image
from .objects import collection, contour_item
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .processing import gray_image, image_value
from .result_graphics import ACCEPTED
from .selection import SELECTION_INPUTS, contains, selection_mask

MAX_SWEEP_PIXELS = 64_000_000
MAX_CANDIDATES = 2048


def rectangle_geometry(contour, p):
    perimeter = cv2.arcLength(contour, True)
    quad = cv2.approxPolyDP(contour, float(p["perimeter_fraction"]) * perimeter, True)
    if len(quad) != 4 or not cv2.isContourConvex(quad):
        return None
    signed_area = cv2.contourArea(quad, oriented=True)
    area = abs(signed_area)
    if area < p["minimum_area"]:
        return None
    points = quad[:, 0]
    if signed_area < 0:
        points = points[::-1]
    first = np.lexsort((points[:, 1], points.sum(axis=1)))[0]
    points = np.roll(points, -first, axis=0)
    sides = np.roll(points, -1, axis=0).astype(np.float64) - points
    lengths = np.linalg.norm(sides, axis=1)
    unit = sides / lengths[:, None]
    cosines = np.sum(unit * np.roll(unit, 1, axis=0), axis=1)
    deviation = float(np.degrees(np.arcsin(np.clip(np.max(np.abs(cosines)), 0, 1))))
    side_ratio = float(lengths.max() / lengths.min())
    if deviation > p["angle_tolerance"] or (
        p["maximum_side_ratio"] and side_ratio > p["maximum_side_ratio"]
    ):
        return None
    return points, area, deviation, side_ratio


def mask_passes(channel, p):
    if p["use_canny"]:
        edges = cv2.Canny(
            channel, p["canny_low"], p["canny_high"], apertureSize=int(p["canny_aperture"])
        )
        yield "canny", cv2.dilate(edges, None, iterations=int(p["canny_dilate"]))
    for threshold in range(int(p["threshold_step"]), 255, int(p["threshold_step"])):
        yield threshold, cv2.threshold(channel, threshold, 255, cv2.THRESH_BINARY)[1]


def nonoverlapping(candidates, limit):
    accepted = []
    for points, area, deviation, ratio, channel, level in sorted(
        candidates, key=lambda row: (row[2], -row[1])
    ):
        shape = points.astype(np.float32)
        duplicate = False
        for other, other_area, *_ in accepted:
            intersection, _ = cv2.intersectConvexConvex(shape, other)
            if intersection >= limit * (area + other_area - intersection):
                duplicate = True
                break
        if not duplicate:
            accepted.append((shape, area, deviation, ratio, channel, level))
    return accepted


class FindRectangles(Block):
    type_id, title = "inspect.find_rectangles", "Find near-right-angle rectangles"
    category, block_type, subtype = "Inspection", "Inspection", "Geometry"
    inputs = SELECTION_INPUTS
    outputs = (
        Port("rectangles", "data"),
        Port("count", "number"),
        Port("measurements", "data"),
        Port("overlay", required=False),
    )
    defaults = {
        "channel_mode": "per_channel",
        "smoothing_kernel": 5,
        "threshold_step": 26,
        "use_canny": True,
        "canny_low": 0.0,
        "canny_high": 50.0,
        "canny_aperture": "5",
        "canny_dilate": 1,
        "perimeter_fraction": 0.02,
        "minimum_area": 1000.0,
        "border_margin": 1,
        "angle_tolerance": 5.74,
        "maximum_side_ratio": 0.0,
        "duplicate_iou": 0.75,
    }
    parameter_choices = {
        "channel_mode": ("per_channel", "grayscale"),
        "canny_aperture": ("3", "5", "7"),
    }
    parameter_ranges = {
        "smoothing_kernel": NumericRange(1, 31, whole=True, odd=True),
        "threshold_step": NumericRange(4, 254, whole=True),
        "canny_low": NumericRange(0, 4096),
        "canny_high": NumericRange(0, 4096),
        "canny_dilate": NumericRange(0, 4, whole=True),
        "perimeter_fraction": NumericRange(0.001, 0.25),
        "minimum_area": NumericRange(1),
        "border_margin": NumericRange(0, 4096, whole=True),
        "angle_tolerance": NumericRange(0, 45),
        "maximum_side_ratio": NumericRange(1, zero_allowed=True),
        "duplicate_iou": NumericRange(0.1, 1),
    }
    parameter_help = {
        "channel_mode": "Sweep color channels separately, or sweep one luminance plane.",
        "smoothing_kernel": "Odd Gaussian kernel width in pixels. Use 1 to skip smoothing.",
        "threshold_step": "Repeat a binary contour pass at multiples of this 8-bit level.",
        "use_canny": "Also run a Canny edge pass before the binary threshold sweep.",
        "canny_aperture": "Sobel aperture for the Canny pass.",
        "canny_dilate": "Number of 3 × 3 dilation passes after Canny. Zero keeps the edges.",
        "perimeter_fraction": "Polygon approximation tolerance as a fraction of contour perimeter.",
        "minimum_area": "Minimum area of the fitted quadrilateral in square pixels.",
        "border_margin": "Minimum distance of all vertices from the image boundary in pixels.",
        "angle_tolerance": "Maximum deviation from 90 degrees at any fitted corner.",
        "maximum_side_ratio": "Longest side divided by shortest side. Zero accepts any ratio.",
        "duplicate_iou": "Suppress fits at or above this polygon intersection-over-union.",
    }
    input_help = {
        "mask": "Keep rectangles whose center and four vertices are inside the selection.",
        "region": "Intersect a region with the optional mask for center and vertex selection.",
    }
    output_help = {
        "rectangles": "Contour collection with ordered corners and channel/threshold provenance.",
        "measurements": "Number of detection passes, eligible contours, and duplicates removed.",
    }
    description = "Find and deduplicate convex four-corner fits with near-right angles."
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["use_canny"] and p["canny_high"] <= p["canny_low"]:
            raise ValidationError(
                "Canny high threshold must exceed the low threshold", "canny_high"
            )

    def process(self, inputs):
        source, p = inputs["image"], self.parameters
        height, width = source.shape[:2]
        color = source.ndim == 3 and p["channel_mode"] == "per_channel"
        passes = (254 // int(p["threshold_step"]) + int(p["use_canny"])) * (3 if color else 1)
        if height * width * passes > MAX_SWEEP_PIXELS:
            raise ValidationError("Reduce the image size or increase Threshold step for this sweep")
        if color:
            working = format_image(image_value(source, canonical=True), "bgr", "uint8")
        else:
            working = gray_image(source, (np.uint8,), auto_depth=True)
        kernel = int(p["smoothing_kernel"])
        if kernel > 1:
            working = cv2.GaussianBlur(working, (kernel, kernel), 0)
        planes = (
            zip(("blue", "green", "red"), cv2.split(working), strict=True)
            if color
            else (("gray", working),)
        )
        selection = selection_mask(inputs, source)
        candidates = {}
        eligible = 0
        margin = int(p["border_margin"])
        for channel, pixels in planes:
            for level, mask in mask_passes(pixels, p):
                contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    fit = rectangle_geometry(contour, p)
                    if fit is None:
                        continue
                    points = fit[0]
                    if np.any(points.min(axis=0) < margin) or np.any(
                        points.max(axis=0) >= (width - margin, height - margin)
                    ):
                        continue
                    if selection is not None and (
                        not contains(selection, points.mean(axis=0))
                        or not all(contains(selection, point) for point in points)
                    ):
                        continue
                    eligible += 1
                    candidates.setdefault(points.tobytes(), (*fit, channel, level))
                    if len(candidates) > MAX_CANDIDATES:
                        raise ValidationError(
                            "Too many rectangle candidates. Increase Minimum area."
                        )
        kept = nonoverlapping(candidates.values(), p["duplicate_iou"])
        items = []
        for points, _, deviation, ratio, channel, level in kept:
            item = contour_item(points, len(items))
            item["geometry"].update(
                channel=channel,
                threshold=level,
                maximum_corner_error_degrees=deviation,
                longest_to_shortest_side=ratio,
            )
            items.append(item)
        drawings = {}
        overlay = NO_VALUE
        if self.generate_graphics:
            objects = tuple(
                graphic_object("polyline", item["geometry"]["points"], ACCEPTED, closed=True)
                for item in items
            )
            overlay = overlay_image(source)
            identity = np.eye(3)
            for line in objects:
                draw_object(overlay, line, identity)
            if objects:
                drawings["Rectangles"] = GraphicDrawing(objects)
        return Result(
            {
                "rectangles": collection("contours", items, source, self.input_payloads["image"]),
                "count": len(items),
                "overlay": overlay,
                "measurements": {
                    "passes": passes,
                    "eligible_candidates": eligible,
                    "duplicates_suppressed": eligible - len(items),
                },
            },
            passed=bool(items),
            fail_reasons=[] if items else ["rectangles_not_found"],
            message=f"{len(items)} rectangles",
            drawings=drawings,
        )
