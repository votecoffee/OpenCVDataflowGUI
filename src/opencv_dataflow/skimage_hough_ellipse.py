"""Rank elliptical Hough hypotheses on a sparse binary edge map."""

import math

import cv2
import numpy as np

from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_object
from .images import DepthArray
from .objects import collection, ellipse_item
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .result_graphics import ACCEPTED
from .selection import SELECTION_INPUTS, selection_mask
from .skimage_regions import INSTALL

_MAX_AXIS = 8192
_MAX_PIXELS = 2_097_152
_MAX_EDGES = 512
_MAX_BINS = 65536
_MAX_PAIR_CELLS = 128_000_000


def _hypotheses(edges, count, p, minor_limit):
    if count < max(3, int(p["minimum_votes"])):
        return [], 0, 0
    points = cv2.findNonZero(edges).reshape(-1, 2)
    if np.linalg.matrix_rank(points - points[0]) < 2:
        return [], 0, 0

    accuracy = float(p["accuracy"])
    # The native loop builds a histogram of squared minor radii for each endpoint pair.
    bins = 1 + math.ceil((minor_limit / accuracy) ** 2)
    if bins > _MAX_BINS or bins * math.comb(count, 2) > _MAX_PAIR_CELLS:
        raise ValidationError(
            "Hough ellipse accumulator work limit exceeded. Reduce the minor radius or "
            "edge count, or increase Accuracy.",
            "maximum_minor_radius",
            "accuracy",
        )
    try:
        from skimage.transform import hough_ellipse
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    try:
        native = hough_ellipse(
            edges,
            threshold=int(p["minimum_votes"]) - 1,
            accuracy=accuracy,
            min_size=int(p["minimum_size"]),
            max_size=minor_limit,
        )
    except ValueError as exc:
        if "zero-size array to reduction operation maximum" not in str(exc):
            raise
        raise ValidationError(
            "Native Hough ellipse could not form a minor-axis bin. Try a finer Accuracy "
            "or remove nearly collinear edges.",
            "accuracy",
        ) from exc
    if not len(native):
        return [], 0, bins

    fits = []
    indices = np.argsort(-native["accumulator"], kind="stable")
    for row in native[indices]:
        votes, y, x, rows, columns, orientation = row.tolist()
        if min(rows, columns) <= 0 or not np.isfinite([y, x, rows, columns, orientation]).all():
            continue
        # Native radii describe row and column axes before rotation.
        angle = math.degrees(orientation) + (90 if rows >= columns else 0)
        fits.append(
            {
                "shape": "ellipse",
                "center": [x, y],
                "axis_lengths": [2 * max(rows, columns), 2 * min(rows, columns)],
                "angle_degrees": angle % 180,
                "votes": votes,
            }
        )
        if len(fits) >= p["maximum_results"]:
            break
    return fits, len(native), bins


class HoughEllipse(Block):
    type_id, title = "skimage.hough_ellipse", "Hough ellipse detection"
    category = block_type = "Inspection"
    subtype = "Features"
    description = "Detect and rank rotated ellipse hypotheses from sparse edges."
    inputs = SELECTION_INPUTS
    outputs = (
        Port("image"),
        Port("ellipses", "data"),
        Port("collection", "data"),
        Port("best_fit", "data", required=False),
        Port("count", "number"),
        Port("report", "data"),
    )
    defaults = {
        "minimum_votes": 10,
        "accuracy": 2.0,
        "minimum_size": 4,
        "maximum_minor_radius": 0,
        "maximum_results": 8,
        "require_match": True,
    }
    parameter_ranges = {
        "minimum_votes": NumericRange(1, _MAX_EDGES, whole=True),
        "accuracy": NumericRange(0.1, 32),
        "minimum_size": NumericRange(1, _MAX_AXIS, whole=True),
        "maximum_minor_radius": NumericRange(0, _MAX_AXIS, whole=True),
        "maximum_results": NumericRange(1, 128, whole=True),
    }
    parameter_help = {
        "minimum_votes": "Inclusive vote threshold for a minor-axis histogram peak.",
        "accuracy": "The native histogram bin width is Accuracy squared. Larger bins merge votes.",
        "minimum_size": "Endpoint separation must exceed this value, in pixels. "
        "The native vote step also excludes edges this close to a candidate center.",
        "maximum_minor_radius": "Cap the native minor-radius votes in pixels. Zero uses "
        "half the shorter image side, rounded to a whole pixel.",
        "maximum_results": "Limit returned hypotheses in descending vote order.",
        "require_match": "Fail the inspection if no valid ellipse hypothesis is found.",
    }
    input_help = {
        "image": "8-bit monochrome edge map. Each nonzero pixel can cast one vote per pair.",
        "mask": "Only nonzero edge pixels inside the mask can vote.",
        "region": "Only edge pixels inside the region can vote. Intersects the mask.",
    }
    output_help = {
        "image": "Original edge image, used as the background for result drawings.",
        "ellipses": "Vote-ranked hypotheses with full axis lengths and the major-axis angle.",
        "collection": "Ellipse collection for sorting and filtering. Strength is the vote count.",
        "best_fit": "Highest-vote hypothesis, usable by Region from fitted shape.",
        "count": "Number of returned hypotheses. Nearby hypotheses can describe the same ellipse.",
        "report": "Selected edge pixels, native candidate count and accumulator limits.",
    }
    payload_reference = "image"
    flow_primary = ("image",)
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["require_match"]) is not bool:
            raise ValidationError("Require match must be on or off", "require_match")

    def process(self, inputs):
        image = inputs["image"]
        if isinstance(image, DepthArray) or image.ndim != 2 or image.dtype != np.uint8:
            raise ValidationError("Hough ellipse requires an 8-bit monochrome edge map")
        if not image.size or max(image.shape) > _MAX_AXIS or image.size > _MAX_PIXELS:
            raise ValidationError(
                "Use a nonempty edge map up to 8192 per axis and 2,097,152 pixels"
            )
        selected = selection_mask(inputs, image)
        edges = (
            np.asarray(image) if selected is None else cv2.bitwise_and(image, image, mask=selected)
        )
        count = cv2.countNonZero(edges)
        if count > _MAX_EDGES:
            raise ValidationError(
                "Hough ellipse accepts up to 512 voting edges. Use a tighter region."
            )
        p = self.parameters
        minor_limit = int(p["maximum_minor_radius"]) or round(min(image.shape) / 2)
        fits, native_count, bins = _hypotheses(edges, count, p, minor_limit)
        items = []
        for index, fit in enumerate(fits):
            item = ellipse_item(fit, index)
            item["metrics"]["strength"] = fit["votes"]
            items.append(item)

        drawings = {}
        if self.generate_graphics and items:
            outlines = [
                graphic_object(
                    "polyline",
                    item["geometry"]["points"],
                    ACCEPTED if index == 0 else (175, 180, 255),
                    closed=True,
                    thickness=2 if index == 0 else 1,
                )
                for index, item in enumerate(items)
            ]
            top = fits[0]
            outlines.append(
                graphic_object("label", (top["center"],), ACCEPTED, text=f"{top['votes']} votes")
            )
            drawings["Hough ellipses"] = GraphicDrawing(tuple(outlines))

        passed = bool(fits) or not p["require_match"]
        return Result(
            {
                "image": image,
                "ellipses": fits,
                "collection": collection("ellipses", items, image, self.input_payloads["image"]),
                "best_fit": fits[0] if fits else NO_VALUE,
                "count": len(fits),
                "report": {
                    "edge_pixel_count": count,
                    "native_candidate_count": native_count,
                    "minor_radius_limit": minor_limit,
                    "maximum_bins_per_pair": bins,
                },
            },
            drawings=drawings,
            passed=passed,
            fail_reasons=[] if passed else ["hough_ellipse_no_match"],
            message=f"{len(fits)} ellipse hypotheses from {count} edge pixels",
        )
