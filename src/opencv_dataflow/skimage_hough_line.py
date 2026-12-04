"""Scikit-image Hough accumulators and supported line segments."""

import math

import cv2
import numpy as np

from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_object
from .hough_geometry import supported_lines
from .images import DepthArray, ImageArray
from .objects import collection
from .parameter_validation import NumericRange, ValidationError
from .payloads import frame
from .result_graphics import ACCEPTED
from .selection import SELECTION_INPUTS, selection_mask
from .skimage_regions import INSTALL

_MAX_AXIS = 16384
_MAX_PIXELS = 8_388_608
_MAX_EDGES = 1_000_000
_MAX_CELLS = 4_194_304
_MAX_VOTE_WORK = 64_000_000
_MAX_PEAK_WORK = 64_000_000


def _peak_bins(accumulator, angles, distances, native_peaks, rho_radius, theta_radius):
    rows, cols = accumulator.shape
    peaks, seen = [], set()
    for votes, theta, rho in zip(*native_peaks, strict=True):
        row = round(float(rho - distances[0]))
        col = int(np.searchsorted(angles, theta))
        if accumulator[row, col] != votes:
            # Native plateau centroids can land beside the bin that supplied the peak response.
            r0, r1 = max(0, row - rho_radius), min(rows, row + rho_radius + 1)
            c0, c1 = max(0, col - theta_radius), min(cols, col + theta_radius + 1)
            y, x = np.nonzero(accumulator[r0:r1, c0:c1] == votes)
            if not len(y):
                raise ValidationError("A native Hough peak has no matching accumulator bin")
            y, x = y + r0, x + c0
            nearest = np.argmin((y - row) ** 2 + (x - col) ** 2)
            row, col = int(y[nearest]), int(x[nearest])
        if (row, col) not in seen:
            peaks.append((votes, distances[row], angles[col]))
            seen.add((row, col))
    return sorted(peaks, key=lambda peak: -int(peak[0]))


def _line_transform(edges, edge_count, parameters):
    p = parameters
    bins = int(p["angle_bins"])
    limit = int(p["maximum_lines"])
    # Native Hough rho uses unit steps with this symmetric extent.
    rows = 2 * math.ceil(math.hypot(*edges.shape)) + 1
    if rows * bins > _MAX_CELLS:
        raise ValidationError("Hough accumulator exceeds 4,194,304 cells. Reduce angle bins.")
    if edge_count * (bins + limit) > _MAX_VOTE_WORK:
        raise ValidationError("Hough vote work limit exceeded. Narrow the edge selection.")
    start = float(p["theta_start_degrees"])
    theta = np.deg2rad(np.linspace(start, start + 180, bins, endpoint=False))
    try:
        from skimage.transform import hough_line, hough_line_peaks
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    accumulator, angles, distances = hough_line(edges, theta=theta)

    minimum = int(p["minimum_votes"])
    # The native comparison is strict. Zero selects the native half-maximum policy.
    threshold = minimum - 1 if minimum else 0.5 * int(accumulator.max())
    rho_radius = int(p["min_distance"])
    theta_radius = min(int(p["min_angle"]), bins)
    eligible_cells = int(np.count_nonzero(accumulator > threshold))
    if eligible_cells * (2 * rho_radius + 1) * (2 * theta_radius + 1) > _MAX_PEAK_WORK:
        raise ValidationError(
            "Hough peak suppression work limit exceeded. Raise minimum votes or reduce the radii."
        )
    peaks = []
    if eligible_cells:
        native_peaks = hough_line_peaks(
            accumulator,
            angles,
            distances,
            min_distance=rho_radius,
            min_angle=theta_radius,
            threshold=threshold,
            num_peaks=limit,
        )
        peaks = _peak_bins(accumulator, angles, distances, native_peaks, rho_radius, theta_radius)
    return accumulator, distances, peaks


def _vote_heatmap(votes):
    gray = cv2.normalize(votes, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    if max(gray.shape) > 1200:
        scale = 1200 / max(gray.shape)
        size = tuple(max(1, round(axis * scale)) for axis in gray.shape[::-1])
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


class SkimageHoughLine(Block):
    type_id, title = "skimage.hough_line", "Hough line peaks (scikit-image)"
    category = block_type = "Inspection"
    subtype = "Features"
    description = "Vote in angle and distance space, then recover finite lines from the peaks."
    inputs = SELECTION_INPUTS
    outputs = (
        Port("image"),
        Port("accumulator"),
        Port("axes", "data"),
        Port("polar_lines", "data"),
        Port("collection", "data"),
        Port("count", "number"),
        Port("edge_pixel_count", "number"),
    )
    defaults = {
        "angle_bins": 180,
        "theta_start_degrees": -90.0,
        "minimum_votes": 0,
        "min_distance": 9,
        "min_angle": 10,
        "maximum_lines": 32,
        "minimum_lines": 1,
        "support_distance": 0.0,
    }
    parameter_ranges = {
        "angle_bins": NumericRange(2, 1440, whole=True),
        "theta_start_degrees": NumericRange(-180, 180),
        "minimum_votes": NumericRange(0, _MAX_EDGES, whole=True),
        "min_distance": NumericRange(0, 256, whole=True),
        "min_angle": NumericRange(0, 256, whole=True),
        "maximum_lines": NumericRange(1, 512, whole=True),
        "minimum_lines": NumericRange(0, 512, whole=True),
        "support_distance": NumericRange(0, _MAX_AXIS),
    }
    parameter_help = {
        "angle_bins": "Uniform normal directions over a half-turn. One bin is 180/N degrees.",
        "theta_start_degrees": "First normal direction. Zero is the normal of a vertical line.",
        "minimum_votes": "Inclusive vote threshold. Zero uses half the strongest vote, exclusive.",
        "min_distance": "Native peak suppression radius in rho bins, each one pixel wide.",
        "min_angle": "Native peak suppression radius in angle bins.",
        "maximum_lines": "Maximum native peaks to inspect, ranked by votes.",
        "minimum_lines": "Fewest supported segments needed to pass. Zero allows an empty result.",
        "support_distance": "Maximum edge-to-line distance. Zero uses half a rho bin.",
    }
    input_help = {
        "image": "8-bit monochrome edge map. Every selected nonzero pixel contributes one vote.",
        "mask": "Only edge pixels within the mask can vote or extend a segment.",
        "region": "Only edge pixels within this region and any mask can vote.",
    }
    output_help = {
        "image": "Original edge map. Line graphics use this grid.",
        "accumulator": "Exact vote counts in float32. Rows are rho and columns are theta.",
        "axes": "Origin and spacing of each accumulator axis, plus its source frame.",
        "polar_lines": "Peak vote counts, signed distance, normal angle and support counts.",
        "collection": "Finite spans over supporting edges, usable by line collection tools.",
    }
    payload_reference = "image"
    flow_primary = ("image",)
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["minimum_lines"] > p["maximum_lines"]:
            raise ValidationError("Minimum lines exceeds maximum lines", "minimum_lines")

    def process(self, inputs):
        image = inputs["image"]
        if isinstance(image, DepthArray) or image.ndim != 2 or image.dtype != np.uint8:
            raise ValidationError("Hough line peaks requires an 8-bit monochrome edge map")
        if not image.size or max(image.shape) > _MAX_AXIS or image.size > _MAX_PIXELS:
            raise ValidationError(
                "Use a nonempty edge map up to 16,384 per axis and 8,388,608 pixels"
            )
        selected = selection_mask(inputs, image)
        edges = (
            np.asarray(image) if selected is None else cv2.bitwise_and(image, image, mask=selected)
        )
        count = cv2.countNonZero(edges)
        if count > _MAX_EDGES:
            raise ValidationError("Hough line peaks accepts up to one million voting edges")
        p = self.parameters
        native, rho, peaks = _line_transform(edges, count, p)
        items, polar = [], []
        if peaks:
            points = cv2.findNonZero(edges).reshape(-1, 2)
            support = float(p["support_distance"]) or 0.5
            items, polar = supported_lines(peaks, points, support, image.shape[::-1])
            items = [item for item in items if item["metrics"]["length"] > 0]

        source = self.input_payloads["image"]
        rows, cols = native.shape
        axes = {
            "model": "hough_line_axes_v1",
            "source_spatial": source["spatial"],
            "rho_bins": rows,
            "rho_start_pixels": float(rho[0]),
            "rho_step_pixels": 1.0,
            "theta_bins": cols,
            "theta_start_degrees": float(p["theta_start_degrees"]),
            "theta_step_degrees": 180 / cols,
        }
        root = f"{self.id}:hough-line:{rows}:{cols}:{axes['theta_start_degrees']}"
        context = {"spatial": frame([cols, rows], root), "hough_axes": axes}
        votes = ImageArray(native.astype(np.float32), "gray")
        drawings = {}
        if self.generate_graphics and items:
            lines = tuple(
                graphic_object("polyline", item["geometry"]["points"], ACCEPTED, thickness=1)
                for item in items
            )
            drawings["Hough line spans"] = GraphicDrawing(lines)
        passed = len(items) >= p["minimum_lines"]
        return Result(
            {
                "image": image,
                "accumulator": votes,
                "axes": axes,
                "polar_lines": polar,
                "collection": collection("lines", items, image, source),
                "count": len(items),
                "edge_pixel_count": count,
            },
            payloads={"accumulator": context, "axes": context},
            graphics={"Vote heatmap": _vote_heatmap(votes)} if self.capture_graphics else {},
            drawings=drawings,
            passed=passed,
            fail_reasons=[] if passed else ["skimage_hough_line_below_minimum"],
            message=f"{len(items)} supported lines from {count} voting edges",
        )
