"""Pose-relative intensity scans for paired-edge width, position and continuity inspection."""

from itertools import groupby

import cv2
import numpy as np

from .core import Block, Port, Result
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .poses import pose_for_image
from .processing import finite, gray_image, integer
from .selection import SELECTION_INPUTS, selection_mask


def paired_edges(profile, step, polarity, minimum, first_window=(0, 1), second_window=(0, 1)):
    gradient = polarity * np.diff(profile) / step
    positions = (np.arange(gradient.size) + 0.5) / gradient.size
    first = (positions >= first_window[0]) & (positions <= first_window[1])
    second = (positions >= second_window[0]) & (positions <= second_window[1])
    rising = np.flatnonzero(first & (gradient > 0) & (gradient >= minimum))
    falling = np.flatnonzero(second & (gradient < 0) & (-gradient >= minimum))
    if not rising.size or not falling.size:
        return None
    strength = np.minimum(gradient[rising, None], -gradient[None, falling])
    strength[rising[:, None] >= falling] = 0
    i, j = np.unravel_index(np.argmax(strength), strength.shape)
    return np.array([rising[i] + 0.5, falling[j] + 0.5]) if strength[i, j] > 0 else None


class BeadCalipers(Block):
    type_id, title = "inspect.bead_calipers", "Paired-edge bead calipers"
    category, block_type, subtype = "Inspection", "Inspection", "Measurements"
    inputs = (*SELECTION_INPUTS, Port("pose", "data", required=False))
    outputs = (
        Port("measurements", "data"),
        Port("points", "data"),
        Port("mean_width", "number", required=False),
        Port("pass_fraction", "number"),
        Port("longest_gap", "number"),
        Port("longest_rejected_run", "number"),
        Port("overlay", required=False),
    )
    defaults = {
        "start": [20.0, 50.0],
        "end": [80.0, 50.0],
        "scan_count": 5,
        "scan_span": 20.0,
        "samples": 121,
        "smoothing_sigma": 0.8,
        "polarity": "bright",
        "interpolation": "linear",
        "min_gradient": 10.0,
        "first_edge_window": [0.0, 1.0],
        "second_edge_window": [0.0, 1.0],
        "min_width": 0.0,
        "max_width": 0.0,
        "target_center_offset": 0.0,
        "max_center_offset": -1.0,
        "min_pass_fraction": 1.0,
        "maximum_gap": -1,
        "maximum_rejected_run": -1,
        "draw_overlay": True,
    }
    parameter_choices = {"polarity": ("bright", "dark"), "interpolation": ("linear", "nearest")}
    parameter_ranges = {
        "target_center_offset": NumericRange(-1_000_000, 1_000_000),
        "max_center_offset": NumericRange(-1),
        "maximum_rejected_run": NumericRange(-1, 128, whole=True),
    }
    parameter_help = {
        "start": "Base scan start [x,y] in image pixels or local pose pixels.",
        "end": "Base scan end [x,y] in the same frame as start.",
        "scan_span": "Total spacing from first to last scan, perpendicular to the base scan.",
        "smoothing_sigma": "Gaussian smoothing along each scan, in sample units. Zero disables.",
        "min_gradient": "Minimum intensity change per local pixel for each edge.",
        "first_edge_window": "Fractional [start, end] search band for the first edge.",
        "second_edge_window": "Fractional [start, end] search band for the second edge.",
        "max_width": "Maximum accepted edge spacing. Zero disables the upper bound.",
        "target_center_offset": "Expected signed offset from the scan midpoint, in local pixels. "
        "Positive points toward End.",
        "max_center_offset": "Allowed absolute deviation from the target center offset. "
        "Negative disables position inspection.",
        "maximum_gap": "Maximum consecutive scans with missing measurements. -1 disables.",
        "maximum_rejected_run": "Maximum consecutive missing or out-of-tolerance scans. "
        "-1 disables this judgment.",
    }
    output_help = {
        "longest_gap": "Longest consecutive run of scans without a measurement.",
        "longest_rejected_run": "Longest consecutive run of scans that did not pass. "
        "Includes measured tolerance failures and missing scans.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        for name in ("first_edge_window", "second_edge_window"):
            window = p[name]
            if (
                not isinstance(window, (list, tuple)) or len(window) != 2
                or any(type(value) not in (int, float) for value in window)
                or not 0 <= window[0] < window[1] <= 1
            ):
                raise ValidationError("Enter increasing fractions from 0 to 1", name)
        if p["first_edge_window"][0] >= p["second_edge_window"][1]:
            raise ValidationError(
                "The first search band must allow an edge before the second edge",
                "first_edge_window", "second_edge_window",
            )

    def process(self, inputs):
        source = inputs["image"]
        image = gray_image(source, (np.uint8, np.uint16, np.float32))
        height, width = image.shape
        if max(height, width) >= 32767:
            raise ValueError("Caliper remapping requires image axes below 32767 pixels")
        p = self.parameters
        endpoints = np.asarray([p["start"], p["end"]], np.float64)
        if (
            endpoints.shape != (2, 2)
            or not np.isfinite(endpoints).all()
            or np.max(np.abs(endpoints)) > 1_000_000
        ):
            raise ValueError("Caliper endpoints must be finite [x,y] positions")
        delta = endpoints[1] - endpoints[0]
        length = float(np.linalg.norm(delta))
        if length <= 1e-6:
            raise ValueError("Caliper endpoints must differ")
        samples = integer(p["samples"], "Samples", 3, 1024)
        scans = integer(p["scan_count"], "Scan count", 1, 128)
        span = finite(p["scan_span"], "Scan span", 0)
        sigma = finite(p["smoothing_sigma"], "Smoothing sigma", 0)
        if span > 1_000_000 or sigma > 100:
            raise ValueError("Scan span and smoothing sigma exceed their limits")
        minimum_gradient = finite(p["min_gradient"], "Minimum gradient", 0)
        low = finite(p["min_width"], "Minimum width", 0)
        high = finite(p["max_width"], "Maximum width", 0)
        offset_limit = float(p["max_center_offset"])
        target_offset = float(p["target_center_offset"])
        check_position = offset_limit >= 0
        if check_position and abs(target_offset) > length / 2:
            raise ValidationError("Target center must lie on the scan", "target_center_offset")
        minimum_fraction = finite(p["min_pass_fraction"], "Minimum pass fraction", 0)
        if (high and high < low) or minimum_fraction > 1:
            raise ValueError("Invalid width range or pass fraction")
        maximum_gap = integer(p["maximum_gap"], "Maximum gap", -1, 128)
        distances = np.linspace(0, length, samples)
        step = length / (samples - 1)
        normal = np.array([-delta[1], delta[0]]) / length
        offsets = np.linspace(-span / 2, span / 2, scans) if scans > 1 else np.zeros(1)
        local = endpoints[0] + offsets[:, None, None] * normal + distances[:, None] * delta / length
        pose = inputs.get("pose")
        matrix = (
            np.eye(3)
            if pose is None
            else np.asarray(pose_for_image(pose, source)["source_to_target"])
        )
        homogeneous = np.concatenate((local, np.ones((*local.shape[:2], 1))), axis=-1)
        projected = homogeneous @ matrix.T
        if not np.isfinite(projected).all() or np.any(projected[..., 2] <= 1e-9):
            raise ValueError("Caliper scan crosses the pose projection horizon")
        locations = projected[..., :2] / projected[..., 2:]
        in_image = np.all((locations >= 0) & (locations <= [width - 1, height - 1]), axis=(1, 2))
        maps = np.where(in_image[:, None, None], locations, 0).astype(np.float32)
        method = cv2.INTER_LINEAR if p["interpolation"] == "linear" else cv2.INTER_NEAREST
        profiles = cv2.remap(image.astype(np.float32, copy=False), maps, None, method)
        profiles = profiles.astype(np.float64)
        selection = selection_mask(inputs, image)
        in_selection = (
            np.ones(scans, bool)
            if selection is None
            else np.all(cv2.remap(selection.astype(np.float32), maps, None, method) == 255, axis=1)
        )
        if sigma:
            window = 2 * int(np.ceil(3 * sigma)) + 1
            profiles = cv2.GaussianBlur(
                profiles, (window, 1), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE
            )
        overlay = overlay_image(source) if p["draw_overlay"] else NO_VALUE
        draw_objects = self.generate_graphics
        objects, guides, targets = [], [], []
        search_bands = [
            (np.asarray(p[name]), color)
            for name, color in (
                ("first_edge_window", (220, 220, 40)),
                ("second_edge_window", (40, 180, 245)),
            )
            if tuple(p[name]) != (0, 1)
        ]
        identity = np.eye(3)
        polarity = 1 if p["polarity"] == "bright" else -1
        rows, centers, measured = [], [], []
        passing, center_rejected, gap, longest_gap = 0, 0, 0, 0
        for index, profile in enumerate(profiles):
            row = {"scan": index, "scan_offset": float(offsets[index])}
            if not in_image[index]:
                reason, edges = "scan_outside_image", None
            elif not in_selection[index]:
                reason, edges = "scan_outside_selection", None
            else:
                reason = "edge_pair_missing"
                edges = paired_edges(
                    profile, step, polarity, minimum_gradient,
                    p["first_edge_window"], p["second_edge_window"],
                )
            if edges is None:
                gap += 1
                longest_gap = max(longest_gap, gap)
            else:
                gap = 0
                bead_width = float((edges[1] - edges[0]) * step)
                center_offset = float(edges.mean() * step - length / 2)
                indices = np.append(edges, edges.mean())
                # Project sub-sample positions from the local scan to preserve perspective.
                sample_points = local[index, 0] + indices[:, None] * delta / (samples - 1)
                a, b, center = cv2.perspectiveTransform(sample_points[None], matrix)[0]
                measured.append(bead_width)
                centers.append(center.tolist())
                center_error = center_offset - target_offset
                width_ok = bead_width >= low and (not high or bead_width <= high)
                center_ok = not check_position or abs(center_error) <= offset_limit
                center_rejected += not center_ok
                if not width_ok:
                    reason = "width_out_of_tolerance"
                elif not center_ok:
                    reason = "center_out_of_tolerance"
                else:
                    reason = None
                    passing += 1
                row.update(
                    width=bead_width, center_offset=center_offset, center_error=center_error,
                    width_in_tolerance=width_ok,
                    center_in_tolerance=center_ok if check_position else None,
                    edges=[a.tolist(), b.tolist()]
                )
            row["reason"] = reason
            rows.append(row)
            if not in_image[index]:
                continue
            color = (60, 80, 240) if reason else (70, 220, 140)
            if draw_objects:
                objects.append(
                    graphic_object("polyline", locations[index, [0, -1]], color, thickness=1)
                )
                if edges is not None:
                    objects.append(graphic_object("polyline", (a, b), color))
            if overlay is not NO_VALUE:
                start, end = np.rint(locations[index, [0, -1]]).astype(np.int32)
                cv2.line(overlay, tuple(start), tuple(end), color, 1)
            if draw_objects or overlay is not NO_VALUE:
                for window, guide_color in search_bands:
                    endpoint_pair = local[index, 0] + window[:, None] * delta
                    points = cv2.perspectiveTransform(endpoint_pair[None], matrix)[0]
                    guide = graphic_object("polyline", points, guide_color, thickness=1)
                    if draw_objects:
                        guides.append(guide)
                    if overlay is not NO_VALUE:
                        draw_object(overlay, guide, identity)
            if check_position and (draw_objects or overlay is not NO_VALUE):
                point = local[index, 0] + (0.5 + target_offset / length) * delta
                marker = cv2.perspectiveTransform(point.reshape(1, 1, 2), matrix)[0]
                target = graphic_object("marker", marker, (240, 170, 250), marker_size=9)
                if draw_objects:
                    targets.append(target)
                if overlay is not NO_VALUE:
                    draw_object(overlay, target, identity)
            if overlay is not NO_VALUE and edges is not None:
                cv2.line(
                    overlay,
                    tuple(np.rint(a).astype(int)),
                    tuple(np.rint(b).astype(int)),
                    color,
                    2,
                )
        fraction = passing / scans
        reasons = []
        if not measured or fraction < minimum_fraction:
            reasons.append("bead_pass_fraction_below_minimum")
            if center_rejected:
                reasons.append({
                    "code": "bead_center_offset_out_of_tolerance",
                    "message": f"{center_rejected} of {scans} scan centers exceed "
                               f"the {offset_limit:g} px tolerance about {target_offset:g} px",
                })
        if maximum_gap >= 0 and longest_gap > maximum_gap:
            reasons.append("bead_gap_above_maximum")
        rejected_runs = [
            [row["scan"] for row in group]
            for rejected, group in groupby(rows, key=lambda row: row["reason"] is not None)
            if rejected
        ]
        longest_rejected_run = max(map(len, rejected_runs), default=0)
        maximum_rejected_run = p["maximum_rejected_run"]
        run_graphics = []
        if 0 <= maximum_rejected_run < longest_rejected_run:
            reasons.append({
                "code": "bead_rejected_run_above_maximum",
                "message": f"{longest_rejected_run} consecutive caliper scans did not pass "
                           f"(maximum {maximum_rejected_run:g})",
            })
            if draw_objects or overlay is not NO_VALUE:
                for run in rejected_runs:
                    if len(run) <= maximum_rejected_run:
                        continue
                    starts = locations[run, 0]
                    visible = np.all((starts >= 0) & (starts <= [width - 1, height - 1]), axis=1)
                    starts = starts[visible]
                    if not len(starts):
                        continue
                    color = (60, 80, 240)
                    run_graphics.extend((
                        graphic_object("polyline", starts, color, thickness=3),
                        graphic_object(
                            "label", starts[:1], color, text=f"{len(run)} rejected scans",
                        ),
                    ))
                if overlay is not NO_VALUE:
                    for graphic in run_graphics:
                        draw_object(overlay, graphic, identity)
        drawings = {}
        if guides:
            drawings["Caliper search bands"] = GraphicDrawing(tuple(guides))
        if objects:
            drawings["bead calipers"] = GraphicDrawing(tuple(objects))
        if targets:
            drawings["Target bead centers"] = GraphicDrawing(tuple(targets))
        if draw_objects and run_graphics:
            drawings["Excess rejected runs"] = GraphicDrawing(tuple(run_graphics))
        message = f"{passing} of {scans} caliper scans pass, longest gap {longest_gap}"
        if maximum_rejected_run >= 0:
            message += f", longest rejected run {longest_rejected_run}"
        return Result(
            {
                "measurements": rows,
                "points": centers,
                "mean_width": float(np.mean(measured)) if measured else NO_VALUE,
                "pass_fraction": fraction,
                "longest_gap": longest_gap,
                "longest_rejected_run": longest_rejected_run,
                "overlay": overlay,
            },
            graphics={"bead calipers": overlay} if overlay is not NO_VALUE else {},
            drawings=drawings,
            passed=not reasons,
            score=fraction,
            message=message,
            fail_reasons=reasons,
            event_data={"position_rejected_scans": center_rejected} if check_position else {},
        )
