"""Compare the physical boundaries of registered 2D or 3D medical labels."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import geometry, require_medical, sitk_module
from .simpleitk_label_data import (
    MAX_LABELS,
    aligned_medical_input,
    check_label_count,
    compact_labels,
    discover_labels,
    require_integer_labels,
    validate_label_settings,
)

_MAX_BOUNDARY_POINTS = 1_000_000
_MAX_CROPPED_SAMPLES = 64_000_000
_GATE_METRICS = {"hausdorff": "hausdorff", "percentile": "hausdorff_at_percentile"}


def _union_crop(first, second):
    if first is None or second is None:
        return first if second is None else second
    return tuple(
        slice(min(a.start, b.start), max(a.stop, b.stop))
        for a, b in zip(first, second, strict=True)
    )


def _points(mask, neighbors, spacing):
    from scipy.ndimage import binary_erosion

    boundary = mask & ~binary_erosion(mask, structure=neighbors, border_value=0)
    if np.count_nonzero(boundary) > _MAX_BOUNDARY_POINTS:
        raise ValidationError("A label exceeds one million boundary points")
    return np.argwhere(boundary) * spacing


def _directed(distances, percentile):
    if not np.isfinite(distances).all():
        raise ValidationError("Physical boundary distances exceed the finite numeric range")
    return {
        "count": int(distances.size),
        "mean": float(distances.mean()),
        "max": float(distances.max()),
        "percentile": float(np.percentile(distances, percentile)),
    }


def _boundary_metrics(predicted, reference, spacing, neighbors, percentile, tolerance):
    from scipy.spatial import cKDTree

    p = _points(predicted, neighbors, spacing)
    r = _points(reference, neighbors, spacing)
    toward_r = cKDTree(r).query(p)[0]
    toward_p = cKDTree(p).query(r)[0]
    a, b = _directed(toward_r, percentile), _directed(toward_p, percentile)
    count = a["count"] + b["count"]
    return {
        "prediction_to_reference": a,
        "reference_to_prediction": b,
        "hausdorff": max(a["max"], b["max"]),
        "hausdorff_at_percentile": max(a["percentile"], b["percentile"]),
        "mean_surface_distance": (a["mean"] * a["count"] + b["mean"] * b["count"]) / count,
        "boundary_dice_at_tolerance": (
            np.count_nonzero(toward_r <= tolerance) + np.count_nonzero(toward_p <= tolerance)
        )
        / count,
    }


def _label_result(label, predicted, reference, sample_size, distances):
    p, r = int(np.count_nonzero(predicted)), int(np.count_nonzero(reference))
    intersection = int(np.count_nonzero(predicted & reference))
    status = "compared"
    if p == 0 or r == 0:
        status = (
            "both_absent"
            if p == r == 0
            else "missing_prediction"
            if p == 0
            else ("missing_reference")
        )
    return {
        "id": label,
        "status": status,
        "predicted_count": p,
        "reference_count": r,
        "overlap_count": intersection,
        "dice": 2 * intersection / (p + r) if p + r else None,
        "jaccard": intersection / (p + r - intersection) if p + r else None,
        "predicted_physical_size": p * sample_size,
        "reference_physical_size": r * sample_size,
        "signed_physical_size_error": (p - r) * sample_size,
        "absolute_physical_size_error": abs(p - r) * sample_size,
        "relative_physical_size_error": (p - r) / r if r else None,
        "distances": distances,
    }


class MedicalLabelBoundaries(Block):
    type_id, title = "sitk.label_boundaries", "Compare medical label boundaries"
    category, block_type, subtype = "SimpleITK", "Image processing", "Measurements"
    description = "Compare overlap, physical size and calibrated boundary distances by label ID."
    inputs = (
        Port("image", "sitk"),
        Port("reference", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("measurements", "data"), Port("count", "integer"))
    payload_reference = "image"
    process_inputs_readonly = True
    defaults = {
        "label_ids": [],
        "background_label": 0,
        "input_alignment": "same_ticket",
        "connectivity": "face",
        "percentile": 95.0,
        "boundary_tolerance": 1.0,
        "missing_policy": "fail",
        "judge_distance": "report",
        "maximum_distance": 0.0,
        "length_unit": "source units",
    }
    parameter_choices = {
        "input_alignment": ("same_ticket", "physical_grid"),
        "connectivity": ("face", "full"),
        "missing_policy": ("fail", "report"),
        "judge_distance": ("report", *_GATE_METRICS),
    }
    parameter_ranges = {
        "percentile": NumericRange(0, 100),
        "boundary_tolerance": NumericRange(0),
        "maximum_distance": NumericRange(0),
    }
    input_help = {
        "image": "Predicted or candidate scalar integer medical labels.",
        "reference": "Reference labels on the same physical grid.",
        "mask": "Optional same-grid integer mask. Its nonzero samples apply to both inputs.",
    }
    parameter_help = {
        "label_ids": f"Compare these IDs. Empty discovers up to {MAX_LABELS} nonbackground IDs.",
        "background_label": "ID excluded from both inputs.",
        "input_alignment": "Match grids. Same ticket mode also matches known tickets.",
        "connectivity": "Face neighbors or all surrounding neighbors define a boundary sample.",
        "percentile": "Percentile of nearest distances, calculated separately in each direction.",
        "boundary_tolerance": "Physical distance used for the boundary Dice estimate.",
        "missing_policy": "Fail on any absent label or report it with undefined distances.",
        "judge_distance": "Evaluate the maximum Hausdorff or selected percentile, or report only.",
        "maximum_distance": "Maximum accepted physical distance when distance judgment is enabled.",
        "length_unit": "Name of the grid's existing length unit. This setting does not rescale.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        validate_label_settings(self.parameters if parameters is None else parameters)

    def process(self, inputs):
        from scipy.ndimage import find_objects, generate_binary_structure

        sitk, p = sitk_module(), self.parameters
        image = require_medical(inputs["image"])
        reference = aligned_medical_input(self, image, inputs, "reference")
        require_integer_labels(image, "image")
        require_integer_labels(reference, "reference")
        mask = None
        if "mask" in inputs:
            native_mask = aligned_medical_input(self, image, inputs, "mask")
            require_integer_labels(native_mask, "mask")
            mask = sitk.GetArrayViewFromImage(native_mask).reshape(-1)
        a, b = sitk.GetArrayViewFromImage(image), sitk.GetArrayViewFromImage(reference)
        ids = p["label_ids"]
        if not ids:
            background = p["background_label"]
            ids = discover_labels(a, background, mask) | discover_labels(b, background, mask)
            check_label_count(ids)
        ids = sorted(ids)

        grid = geometry(image)
        spacing = grid["spacing_xyz"][::-1]
        sample_size = math.prod(spacing)
        if not math.isfinite(sample_size) or sample_size <= 0:
            raise ValidationError("Physical sample size must be finite and positive")
        dim = grid["dimension"]
        neighbors = generate_binary_structure(dim, 1 if p["connectivity"] == "face" else dim)
        percentile, tolerance = float(p["percentile"]), float(p["boundary_tolerance"])
        rows = []
        if ids:
            pred, truth = (compact_labels(array, ids, mask) for array in (a, b))
            boxes_a, boxes_b = (find_objects(array, max_label=len(ids)) for array in (pred, truth))
            work = 0
            for slot, (label, box_a, box_b) in enumerate(
                zip(ids, boxes_a, boxes_b, strict=True), 1
            ):
                crop = _union_crop(box_a, box_b)
                pred_mask = truth_mask = np.empty(0, dtype=bool)
                if crop is not None:
                    work += math.prod(s.stop - s.start for s in crop)
                    if work > _MAX_CROPPED_SAMPLES:
                        raise ValidationError(
                            "Boundary comparisons exceed the cropped sample budget"
                        )
                    pred_mask, truth_mask = pred[crop] == slot, truth[crop] == slot
                distances = None
                if box_a is not None and box_b is not None:
                    distances = _boundary_metrics(
                        pred_mask, truth_mask, spacing, neighbors, percentile, tolerance
                    )
                rows.append(_label_result(label, pred_mask, truth_mask, sample_size, distances))

        missing = [row["id"] for row in rows if row["distances"] is None]
        gate = _GATE_METRICS.get(p["judge_distance"])
        limit = float(p["maximum_distance"])
        exceeded = [
            row["id"]
            for row in rows
            if gate and row["distances"] is not None and row["distances"][gate] > limit
        ]
        reasons = []
        if missing and p["missing_policy"] == "fail":
            reasons.append(
                {
                    "code": "missing_boundary_labels",
                    "message": f"{len(missing)} labels lack a boundary on one or both sides",
                }
            )
        if exceeded:
            reasons.append(
                {
                    "code": "boundary_distance_exceeded",
                    "message": f"{len(exceeded)} labels exceed the distance limit {limit:g}",
                }
            )
        report = {
            "model": "simpleitk_label_boundaries_v1",
            "grid": grid,
            "length_unit": p["length_unit"].strip(),
            "connectivity": p["connectivity"],
            "percentile": percentile,
            "boundary_tolerance": tolerance,
            "missing_label_ids": missing,
            "over_limit_label_ids": exceeded,
            "items": rows,
        }
        payload = {
            key: value
            for key, value in self.input_payloads["image"].items()
            if key not in ("spatial", "simpleitk", "pyramid")
        }
        return Result(
            {"image": inputs["image"], "measurements": report, "count": len(rows)},
            payloads={"measurements": payload, "count": payload},
            passed=not reasons,
            fail_reasons=reasons,
            message=f"Compared {len(rows) - len(missing)} labels, {len(missing)} missing",
        )
