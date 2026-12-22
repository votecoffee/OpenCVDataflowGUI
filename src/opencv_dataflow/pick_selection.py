"""Filter image-plane pick candidates and rank the ones with visible clearance."""

import cv2
import numpy as np

from .core import Block, Port, Result
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .poses import pose_for_image, projected_rectangle
from .processing import finite, integer
from .selection import contains, selection_mask
from .tickets import ticket_key


def draw_local_polygon(mask, polygon, origin, value):
    vertices = np.rint((polygon - origin) * 256).astype(np.int32)
    cv2.fillConvexPoly(mask, vertices, value, shift=8)


def polygon_window(polygon):
    origin = np.floor(polygon.min(axis=0)).astype(int)
    x, y = origin
    right, bottom = np.ceil(polygon.max(axis=0)).astype(int) + 1
    support = np.zeros((bottom - y, right - x), np.uint8)
    draw_local_polygon(support, polygon, origin, 255)
    return support, (slice(y, bottom), slice(x, right)), origin


def clearance_ring(outer, footprint):
    ring, bounds, origin = polygon_window(outer)
    draw_local_polygon(ring, footprint, origin, 0)
    return ring, bounds


class SelectPickCandidate(Block):
    type_id, title = "inspect.select_pick", "Select pick candidate"
    category, block_type, subtype = "Inspection", "Inspection", "Pick selection"
    inputs = (
        Port("image"),
        Port("matches", "data"),
        Port("occupancy", required=False, visual_type="mask"),
        Port("region", "data", required=False),
        Port("occlusion", required=False, visual_type="mask", required_when_connected=True),
        Port("observed", required=False, visual_type="mask", required_when_connected=True),
    )
    outputs = (
        Port("pose", "data", required=False),
        Port("selected", "data", required=False),
        Port("candidates", "data"),
        Port("count", "number"),
        Port("overlay", required=False),
    )
    defaults = {
        "footprint": [-16.0, -16.0, 32.0, 32.0],
        "clearance": 8.0,
        "min_score": 0.8,
        "target_angle": 0.0,
        "angle_tolerance": 180.0,
        "angle_period": "360",
        "ranking": "downstream",
        "downstream_direction": [0.0, 1.0],
        "maximum_occupied_pixels": 0,
        "require_occupancy": False,
        "require_occlusion_mask": False,
        "maximum_occluded_fraction": 0.0,
        "minimum_observed_ring_fraction": 0.0,
        "draw_overlay": True,
    }
    parameter_choices = {"angle_period": ("360", "180", "90"), "ranking": ("downstream", "score")}
    parameter_ranges = {
        "clearance": NumericRange(0, 10000),
        "min_score": NumericRange(0, 1),
        "angle_tolerance": NumericRange(0, 180),
        "maximum_occupied_pixels": NumericRange(0, 2**31 - 1, whole=True),
        "maximum_occluded_fraction": NumericRange(0, 1),
        "minimum_observed_ring_fraction": NumericRange(0, 1),
    }
    input_help = {
        "image": "Source grid for all positions, masks and regions.",
        "matches": "Pattern or template matches with an image pose and score per candidate.",
        "occupancy": "Aligned uint8 mask of obstacles. Nonzero pixels occupy the clearance ring.",
        "region": "Optional pick region. The pose origin must be inside it.",
        "occlusion": "Same-ticket mask of obstructions over the part itself.",
        "observed": "Same-ticket uint8 validity mask. Nonzero marks observed clearance pixels.",
    }
    output_help = {
        "pose": "The selected image pose. A failed inspection emits no pose.",
        "selected": "Selected candidate, including score, angle error and pose.",
        "candidates": "Candidate rejections, blockers, footprint occlusion and ring observation.",
        "count": "Number of eligible candidates before ranking.",
        "overlay": "Source image with the clearance boxes and the selected pick marked.",
    }
    parameter_help = {
        "footprint": "Part rectangle [x, y, width, height] relative to each supplied pose.",
        "clearance": "Extra margin on all sides of the footprint in local pose pixels.",
        "target_angle": "Desired image pose angle, counterclockwise in degrees.",
        "angle_period": "Set 180 or 90 for a part with twofold or fourfold rotational symmetry.",
        "downstream_direction": "Image-space vector [dx, dy], with positive Y down.",
        "maximum_occupied_pixels": "Maximum nonzero occupancy pixels outside the part footprint.",
        "require_occupancy": "Require an obstacle mask in addition to match footprints.",
        "require_occlusion_mask": "Require a current occlusion mask before selecting a part.",
        "maximum_occluded_fraction": "Inclusive masked fraction allowed inside the part footprint.",
        "minimum_observed_ring_fraction": "Minimum observed fraction of the clearance ring. "
        "A positive limit requires the Observed mask. Zero disables the judgment.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["require_occlusion_mask"]) is not bool:
            raise ValidationError("Use a checkbox value for this setting", "require_occlusion_mask")

    def evidence_mask(self, inputs, port):
        if port not in inputs:
            return None
        image, mask = inputs["image"], inputs[port]
        first, second = (self.input_payloads[key] for key in ("image", port))
        label = "Occlusion mask" if port == "occlusion" else "Observed mask"
        require_same_frame(
            (ValuePacket(image, first), ValuePacket(mask, second)),
            message=f"{label} must use the pick image frame",
        )
        image_ticket, mask_ticket = first.get("ticket"), second.get("ticket")
        if (
            image_ticket is not None and mask_ticket is not None
            and ticket_key(image_ticket) != ticket_key(mask_ticket)
        ):
            raise ValidationError(f"{label} needs the current pick ticket", port)
        return selection_mask({"image": image, "mask": mask}, image, match_mask_frame=False)

    def process(self, inputs):
        image, matches = inputs["image"], inputs["matches"]
        if isinstance(matches, dict) and matches.get("model") == "pattern_matches_v1":
            if not isinstance(matches.get("items"), list) or matches["count"] != len(
                matches["items"]
            ):
                raise ValueError("Pattern match count differs from its items")
            matches = matches["items"]
        if not isinstance(matches, list) or len(matches) > 64:
            raise ValueError("Pick selection requires up to 64 pattern or template match records")
        p = self.parameters
        rectangle = np.asarray(p["footprint"], np.float64)
        if (
            rectangle.shape != (4,)
            or not np.isfinite(rectangle).all()
            or np.max(np.abs(rectangle)) > 10_000
            or np.any(rectangle[2:] <= 0)
        ):
            raise ValueError("Footprint needs finite [x, y, width, height] and positive dimensions")
        margin = finite(p["clearance"], "Clearance", 0)
        if margin > 10_000:
            raise ValueError("Clearance must be at most 10000 local pixels")
        score_min = finite(p["min_score"], "Minimum score", 0)
        tolerance = finite(p["angle_tolerance"], "Angle tolerance", 0)
        if score_min > 1 or tolerance > 180:
            raise ValueError("Minimum score must be at most 1 and angle tolerance at most 180")
        target = finite(p["target_angle"], "Target angle") % 360
        period = int(p["angle_period"])
        direction = np.asarray(p["downstream_direction"], np.float64)
        if direction.shape != (2,) or not np.isfinite(direction).all() or not np.any(direction):
            raise ValueError("Downstream direction must be a finite nonzero [dx,dy] vector")
        direction /= np.max(np.abs(direction))
        direction /= np.linalg.norm(direction)
        maximum_occupied = integer(
            p["maximum_occupied_pixels"], "Maximum occupied pixels", 0, 2**31 - 1
        )
        occupancy = selection_mask({"image": image, "mask": inputs.get("occupancy")}, image)
        if p["require_occupancy"] and occupancy is None:
            raise ValueError("Pick selection requires an occupancy mask")
        region = selection_mask({"image": image, "region": inputs.get("region")}, image)
        occlusion = self.evidence_mask(inputs, "occlusion")
        if p["require_occlusion_mask"] and occlusion is None:
            raise ValidationError("Pick selection requires an occlusion mask", "occlusion")
        observed = self.evidence_mask(inputs, "observed")
        minimum_observed = p["minimum_observed_ring_fraction"]
        candidates, footprints, clearances = [], [], []
        for index, match in enumerate(matches):
            pose = pose_for_image(match.get("pose"), image)
            score = finite(match.get("score"), "Match score", 0)
            if score > 1:
                raise ValueError("Pick match scores must be between 0 and 1")
            matrix = np.asarray(pose["source_to_target"])
            footprint = projected_rectangle(rectangle, matrix)
            outer = projected_rectangle(rectangle, matrix, margin)
            angle_error = abs((pose["angle_degrees"] - target + period / 2) % period - period / 2)
            candidates.append(
                {
                    "index": index,
                    "pose": pose,
                    "score": score,
                    "angle_error": angle_error,
                    "downstream_position": float(direction @ pose["origin"]),
                    "footprint": footprint.tolist(),
                    "clearance": outer.tolist(),
                }
            )
            footprints.append(footprint)
            clearances.append(outer)

        overlay = overlay_image(image) if p["draw_overlay"] else NO_VALUE
        height, width = image.shape[:2]
        eligible = []
        for index, (candidate, outer) in enumerate(zip(candidates, clearances, strict=True)):
            reasons = []
            if candidate["score"] < score_min:
                reasons.append("score_below_minimum")
            if candidate["angle_error"] > tolerance:
                reasons.append("angle_out_of_range")
            if not contains(region, candidate["pose"]["origin"]):
                reasons.append("outside_pick_region")
            in_frame = bool(np.all(outer >= 0) and np.all(outer <= [width - 1, height - 1]))
            if not in_frame:
                reasons.append("clearance_outside_image")
            blockers = [
                other
                for other, footprint in enumerate(footprints)
                if other != index and abs(cv2.intersectConvexConvex(outer, footprint)[0]) > 1e-6
            ]
            if blockers:
                reasons.append("neighbor_in_clearance")
            occupied = ring_pixels = observed_pixels = observed_fraction = None
            if in_frame and (occupancy is not None or observed is not None):
                ring, bounds = clearance_ring(outer, footprints[index])
                if occupancy is not None:
                    occupied = int(np.count_nonzero(ring & occupancy[bounds]))
                if observed is not None:
                    ring_pixels = int(np.count_nonzero(ring))
                    observed_pixels = int(np.count_nonzero(ring & observed[bounds]))
                    observed_fraction = observed_pixels / ring_pixels if ring_pixels else None
            if occupied is not None and occupied > maximum_occupied:
                reasons.append("occupancy_in_clearance")
            if minimum_observed > 0 and in_frame:
                if observed_fraction is None:
                    reasons.append("clearance_observation_unavailable")
                elif observed_fraction < minimum_observed:
                    reasons.append("clearance_observation_below_minimum")
            if observed is not None or minimum_observed > 0:
                candidate.update(
                    ring_pixels=ring_pixels, observed_ring_pixels=observed_pixels,
                    observed_ring_fraction=observed_fraction,
                )
            if occlusion is not None:
                area, hidden, fraction = None, None, None
                if in_frame:
                    body, bounds, _ = polygon_window(footprints[index])
                    area = int(np.count_nonzero(body))
                    hidden = int(np.count_nonzero(body & occlusion[bounds]))
                    fraction = hidden / area if area else None
                    if fraction is None:
                        reasons.append("occlusion_unresolved")
                    elif fraction > p["maximum_occluded_fraction"]:
                        reasons.append("footprint_occluded")
                candidate.update(
                    footprint_pixels=area, occluded_pixels=hidden, occluded_fraction=fraction,
                )
            candidate.update(reasons=reasons, blocking_indices=blockers, occupied_pixels=occupied)
            if not reasons:
                eligible.append(candidate)
        rank = (
            ("downstream_position", "score")
            if p["ranking"] == "downstream"
            else ("score", "downstream_position")
        )
        selected = max(
            eligible,
            key=lambda item: (item[rank[0]], item[rank[1]], -item["index"]),
            default=NO_VALUE,
        )
        found = selected is not NO_VALUE
        drawings = {}
        if overlay is not NO_VALUE:
            objects = [
                graphic_object(
                    "polyline",
                    candidate["clearance"],
                    (60, 80, 240) if candidate["reasons"] else (70, 220, 140),
                    closed=True,
                    thickness=1,
                )
                for candidate in candidates
                if candidate is not selected
            ]
            for candidate in candidates:
                reason_set = candidate["reasons"]
                x, y = candidate["pose"]["origin"]
                if "clearance_observation_below_minimum" in reason_set:
                    fraction = candidate["observed_ring_fraction"]
                    objects.append(graphic_object(
                        "text", [(x + 8, y - 15)], (60, 80, 240),
                        text=f"{fraction:.1%} ring observed",
                    ))
                elif "clearance_observation_unavailable" in reason_set:
                    objects.append(graphic_object(
                        "text", [(x + 8, y - 15)], (60, 80, 240),
                        text="Ring observation unavailable",
                    ))
                if "footprint_occluded" not in reason_set:
                    continue
                color = (60, 80, 240)
                footprint = graphic_object("polyline", candidate["footprint"], color, closed=True)
                objects.append(footprint)
                fraction = candidate["occluded_fraction"]
                objects.append(graphic_object(
                    "text", [(x + 8, y + 18)], color, text=f"{fraction:.1%} occluded",
                ))
            if found:
                origin = selected["pose"]["origin"]
                objects.extend(
                    (
                        graphic_object(
                            "polyline", selected["clearance"], (0, 255, 255), closed=True
                        ),
                        graphic_object("marker", [origin], (0, 255, 255)),
                        graphic_object(
                            "text", [(origin[0] + 8, origin[1])], (0, 255, 255), text="PICK"
                        ),
                    )
                )
            identity = np.eye(3)
            for obj in objects:
                draw_object(overlay, obj, identity)
            if self.generate_graphics and objects:
                drawings["pick clearance"] = GraphicDrawing(tuple(objects))
        failures = [] if found else ["no_pick_candidate"]
        if not found:
            failures.extend(
                reason for reason in (
                    "footprint_occluded", "clearance_observation_below_minimum",
                    "clearance_observation_unavailable",
                )
                if any(reason in item["reasons"] for item in candidates)
            )
        return Result(
            {
                "pose": selected["pose"] if found else NO_VALUE,
                "selected": selected,
                "candidates": candidates,
                "count": len(eligible),
                "overlay": overlay,
            },
            graphics={"pick clearance": overlay} if overlay is not NO_VALUE else {},
            drawings=drawings,
            passed=found,
            score=selected["score"] if found else 0.0,
            message=f"{len(eligible)} of {len(candidates)} candidates eligible",
            fail_reasons=failures,
        )
