"""Inspect a taught round feature with pose-relative radial edge samples."""

import cv2
import numpy as np

from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .poses import pose_for_image
from .processing import gray_image
from .result_graphics import ACCEPTED, REJECTED
from .selection import selection_mask
from .tickets import ticket_key


def _project(points, matrix):
    denominator = points @ matrix[2, :2] + matrix[2, 2]
    if np.any(denominator <= 1e-9):
        raise ValidationError("Radial search crosses the pose projection horizon")
    locations = (points @ matrix[:2, :2].T + matrix[:2, 2]) / denominator[..., None]
    if not np.isfinite(locations).all() or np.max(np.abs(locations)) > 1_000_000:
        raise ValidationError("Radial positions exceed the finite image-coordinate range")
    return locations


class InspectRadialEdges(Block):
    type_id, title = "inspect.radial_edges", "Inspect radial edges"
    category = block_type = "Inspection"
    subtype = "Measurements"
    inputs = (
        Port("image"),
        Port("pose", "data", required=False, required_when_connected=True),
        Port("mask", required=False, required_when_connected=True, visual_type="region"),
        Port("region", "data", required=False, required_when_connected=True, visual_type="region"),
    )
    outputs = (
        Port("report", "data"),
        Port("points", "data"),
        Port("median_radius", "number", required=False),
        Port("pass_fraction", "number"),
    )
    defaults = {
        "center": [0.0, 0.0],
        "search_inner_radius": 4.0,
        "search_outer_radius": 18.0,
        "minimum_radius": 5.0,
        "maximum_radius": 12.0,
        "spokes": 48,
        "radial_samples": 57,
        "transition_width": 1.0,
        "minimum_transition": 25.0,
        "polarity": "dark_inside",
        "edge_selection": "first",
        "minimum_observed_fraction": 0.95,
        "minimum_pass_fraction": 0.8,
    }
    parameter_choices = {
        "polarity": ("dark_inside", "bright_inside"),
        "edge_selection": ("first", "strongest"),
    }
    parameter_ranges = {
        "search_inner_radius": NumericRange(0, 100_000),
        "search_outer_radius": NumericRange(0, 100_000),
        "minimum_radius": NumericRange(0, 100_000),
        "maximum_radius": NumericRange(0, 100_000),
        "spokes": NumericRange(4, 360, whole=True),
        "radial_samples": NumericRange(3, 1024, whole=True),
        "transition_width": NumericRange(1e-6, 100_000),
        "minimum_transition": NumericRange(0),
        "minimum_observed_fraction": NumericRange(0, 1),
        "minimum_pass_fraction": NumericRange(0, 1),
    }
    parameter_help = {
        "center": "Expected [x,y] in image pixels or local pose pixels.",
        "search_inner_radius": "Where the outward search begins, in local pixels.",
        "search_outer_radius": "Where the outward search ends, in local pixels.",
        "minimum_radius": "Smallest accepted edge radius in local pixels, inclusive.",
        "maximum_radius": "Largest accepted edge radius in local pixels, inclusive.",
        "spokes": "Number of uniformly spaced angular searches.",
        "radial_samples": "Number of bilinear samples per spoke, including both endpoints.",
        "transition_width": "Distance between compared brightness samples, "
        "snapped to the sample step.",
        "minimum_transition": "Minimum signed brightness difference in grayscale units.",
        "edge_selection": "Choose the first qualifying outward transition or the strongest one.",
        "minimum_observed_fraction": "Minimum fraction of fully visible, selected spokes.",
        "minimum_pass_fraction": "Minimum fraction of planned spokes with an in-range transition.",
    }
    input_help = {
        "pose": "Optional taught-to-image pose. The center and radii follow this local grid.",
        "mask": "Optional validity mask. Every sample in a spoke must use selected pixels.",
        "region": "Optional validity region, intersected with the mask.",
    }
    output_help = {
        "report": "Per-spoke angle, evidence status, measured radius, and brightness difference.",
        "points": "In-range edge hits in image coordinates, ordered by spoke angle.",
        "median_radius": "Median accepted radius in local pixels when a spoke qualifies.",
    }
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_inputs = ["image", "pose"]
        self.exposed_outputs = ["report", "median_radius"]

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        center = p["center"]
        if (
            not isinstance(center, (list, tuple)) or len(center) != 2
            or any(type(v) not in (int, float) or not -1e6 <= v <= 1e6 for v in center)
        ):
            raise ValidationError("Center must be finite [x,y] within one million pixels", "center")
        inner, outer = p["search_inner_radius"], p["search_outer_radius"]
        if not inner < outer or not inner <= p["minimum_radius"] <= p["maximum_radius"] <= outer:
            raise ValidationError(
                "Keep the accepted radius range inside a nonempty search interval",
                "minimum_radius", "maximum_radius",
            )
        if p["transition_width"] >= outer - inner:
            raise ValidationError(
                "Transition width must be below the search span", "transition_width",
            )

    def process(self, inputs):
        source, p = inputs["image"], self.parameters
        gray = gray_image(source)
        if max(gray.shape) >= 32767:
            raise ValidationError("Radial sampling needs image axes below 32767 pixels")
        pose = inputs.get("pose")
        contexts = list(self.input_payloads.values())
        matrix = np.eye(3)
        if pose is not None:
            try:
                matrix = np.asarray(pose_for_image(pose, source)["source_to_target"])
            except ValueError as error:
                raise ValidationError(str(error)) from error
            contexts.append(pose.get("target_payload", {}))
        tickets = {
            ticket_key(payload["ticket"])
            for payload in contexts if payload.get("ticket") is not None
        }
        if len(tickets) > 1:
            raise ValidationError("Radial inspection inputs must refer to the same ticket")
        count = int(p["spokes"])
        angles = np.linspace(0, 360, count, endpoint=False)
        directions = np.column_stack((np.cos(np.radians(angles)), np.sin(np.radians(angles))))
        center = np.asarray(p["center"], dtype=float)
        radii, step = np.linspace(
            p["search_inner_radius"], p["search_outer_radius"], int(p["radial_samples"]),
            retstep=True,
        )
        delta = min(len(radii) - 1, max(1, round(p["transition_width"] / step)))
        local = center + directions[:, None, :] * radii[None, :, None]
        locations = _project(local, matrix)
        observed = np.all(
            (locations >= 0) & (locations <= [gray.shape[1] - 1, gray.shape[0] - 1]), axis=(1, 2),
        )
        maps = np.where(observed[:, None, None], locations, 0).astype(np.float32)
        selection = selection_mask(inputs, source)
        if selection is not None:
            valid_samples = cv2.remap(selection.astype(np.float32), maps, None, cv2.INTER_LINEAR)
            observed &= (valid_samples == 255).all(axis=1)
        profiles = cv2.remap(gray.astype(np.float32), maps, None, cv2.INTER_LINEAR).astype(float)
        observed &= np.isfinite(profiles).all(axis=1)
        direction = 1 if p["polarity"] == "dark_inside" else -1
        transitions = direction * (profiles[:, delta:] - profiles[:, :-delta])
        eligible = (transitions > 0) & (transitions >= p["minimum_transition"])
        hit = observed & eligible.any(axis=1)
        indexes = np.argmax(eligible if p["edge_selection"] == "first" else transitions, axis=1)
        measured_radius = (radii[indexes] + radii[indexes + delta]) * 0.5
        in_radius = (
            (measured_radius >= p["minimum_radius"]) & (measured_radius <= p["maximum_radius"])
        )
        passed = hit & in_radius
        measured_points = _project(center + directions * measured_radius[:, None], matrix)
        observed_count, detected_count, pass_count = map(
            int, (observed.sum(), hit.sum(), passed.sum()),
        )
        fraction = pass_count / count
        reasons = []
        if not observed_count or observed_count / count < p["minimum_observed_fraction"]:
            reasons.append({
                "code": "radial_edge_insufficient_observation",
                "message": f"Only {observed_count}/{count} spokes are fully observed",
            })
        elif not pass_count or fraction < p["minimum_pass_fraction"]:
            if detected_count and detected_count / count >= p["minimum_pass_fraction"]:
                reasons.append({
                    "code": "radial_edge_radius_out_of_range",
                    "message": f"Only {pass_count}/{count} spokes meet the radius limits",
                })
            else:
                reasons.append({
                    "code": "radial_edge_insufficient_transitions",
                    "message": f"Only {detected_count}/{count} spokes have a qualifying edge",
                })

        status = np.full(count, "unobserved", dtype=object)
        status[observed] = "missing"
        status[hit] = "outside_radius"
        status[passed] = "pass"
        rows = [
            {
                "angle_degrees": float(angles[i]),
                "status": status[i],
                "radius": float(measured_radius[i]) if hit[i] else None,
                "transition": float(transitions[i, indexes[i]]) if hit[i] else None,
                "point": measured_points[i].tolist() if hit[i] else None,
            }
            for i in range(count)
        ]
        drawings = {}
        if self.generate_graphics:
            rings = tuple(
                graphic_object("polyline", _project(center + directions * radius, matrix),
                               (220, 180, 35), closed=True)
                for radius in (p["minimum_radius"], p["maximum_radius"])
            )
            drawings["Accepted radius limits"] = GraphicDrawing(rings)
            for name, selected, color in (
                ("Accepted edge hits", passed, ACCEPTED),
                ("Out-of-range edge hits", hit & ~passed, REJECTED),
            ):
                if selected.any():
                    drawings[name] = GraphicDrawing(tuple(
                        graphic_object("marker", (point,), color, marker_size=5)
                        for point in measured_points[selected]
                    ))

        median_radius = float(np.median(measured_radius[passed])) if pass_count else NO_VALUE
        report = {
            "model": "radial_edge_inspection_v1",
            "units": "pose_px" if pose is not None else "image_px",
            "observed_spokes": observed_count,
            "detected_spokes": detected_count,
            "passing_spokes": pass_count,
            "planned_spokes": count,
            "pass_fraction": fraction,
            "transition_span_px": delta * step,
            "radius_limits": [p["minimum_radius"], p["maximum_radius"]],
            "median_detected_radius": float(np.median(measured_radius[hit]))
            if detected_count else None,
            "spokes": rows,
            "passed": not reasons,
        }
        return Result(
            {"report": report, "points": measured_points[passed].tolist(),
             "median_radius": median_radius, "pass_fraction": fraction},
            passed=not reasons, score=fraction, fail_reasons=reasons, drawings=drawings,
            message=f"{pass_count}/{count} spokes in radius, {detected_count} transitions detected",
        )
