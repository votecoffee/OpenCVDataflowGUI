"""Robust affine registration using segment supporting lines."""

from itertools import combinations
from math import comb

import numpy as np

from .core import Block, Port, Result
from .match_review import paired_points
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, check_spatial

MAX_PAIRS = 1024
MIN_PAIRS = 3
RANK_TOLERANCE = 1e-4


def line_normals(segments):
    directions = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths <= 1e-6):
        raise ValidationError("Each line segment needs two distinct endpoints", "matches")
    return directions[:, (1, 0)] * [-1, 1] / lengths[:, None]


def match_geometry(record):
    if not isinstance(record, dict):
        raise ValidationError("Connect a paired line match record", "matches")
    sizes, contexts = [], []
    for role in ("query", "train"):
        size = record.get(f"{role}_size")
        segments = record.get(f"{role}_segments")
        context = record.get(f"{role}_context", {})
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(type(axis) is not int or not 1 <= axis <= 16384 for axis in size)
            or not isinstance(segments, (list, tuple))
            or len(segments) > MAX_PAIRS
            or not isinstance(context, dict)
        ):
            raise ValidationError(
                f"{role.title()} needs a valid image size and up to {MAX_PAIRS} segments", "matches"
            )
        check_spatial(context, size)
        sizes.append(size)
        contexts.append(context.get("spatial"))
    source, target = paired_points(record, *sizes, geometry="segments")
    return source, target, sizes, contexts


def line_errors(matrix, source, target, source_normal, target_normal):
    linear, translation = matrix[:, :2], matrix[:, 2]
    forward = source @ linear.T + translation - target[:, :1]
    backward = (target - translation) @ np.linalg.inv(linear).T - source[:, :1]
    target_error = np.abs(np.einsum("nki,ni->nk", forward, target_normal))
    source_error = np.abs(np.einsum("nki,ni->nk", backward, source_normal))
    return np.maximum(target_error.max(axis=1), source_error.max(axis=1))


def solve_affine(source, target, normals, sizes, parameters, cancelled):
    source_normal, target_normal = normals
    source_center, target_center = np.asarray(sizes, np.float64) / 2
    scale = max(max(size) for size in sizes)
    points = (source - source_center) / scale
    homogeneous = np.concatenate((points, np.ones((*points.shape[:2], 1))), axis=2)
    # n_t dot (A p + t) equals the supporting line's offset for either source endpoint.
    design = (target_normal[:, None, :, None] * homogeneous[:, :, None, :]).reshape(-1, 2, 6)
    offset = np.sum((target[:, 0] - target_center) / scale * target_normal, axis=1)
    offset = np.repeat(offset[:, None], 2, axis=1)
    threshold = float(parameters["ransac_pixels"])
    best = None
    best_score = (0, -np.inf)

    def consider(rows):
        nonlocal best, best_score
        if cancelled():
            raise InterruptedError("Line registration cancelled")
        values, _, rank, _ = np.linalg.lstsq(
            design[rows].reshape(-1, 6), offset[rows].reshape(-1), rcond=RANK_TOLERANCE
        )
        if rank != 6:
            return False
        matrix = values.reshape(2, 3)
        linear = matrix[:, :2]
        if abs(np.linalg.det(linear)) <= 1e-8 * np.square(linear).sum():
            return False
        matrix[:, 2] = target_center + matrix[:, 2] * scale - linear @ source_center
        error = line_errors(matrix, source, target, source_normal, target_normal)
        mask = error <= threshold
        count = int(mask.sum())
        score = (count, -float(np.square(error[mask]).sum()))
        if count < MIN_PAIRS or score <= best_score:
            return False
        best, best_score = (matrix, mask, error), score
        return True

    count = len(source)
    consider(slice(None))
    if best_score[0] < count:
        trials = int(parameters["maximum_trials"])
        # An axis-aligned rectangle needs all four sides to constrain an affine fit.
        sample_size = min(count, 4)
        if comb(count, sample_size) <= trials:
            samples = combinations(range(count), sample_size)
        else:
            rng = np.random.default_rng(int(parameters["random_seed"]))
            samples = (rng.choice(count, sample_size, replace=False) for _ in range(trials))
        for sample in samples:
            consider(np.asarray(sample))
            if best_score[0] == count:
                break
    if best is not None:
        for _ in range(4):
            previous = best[1]
            if not consider(previous) or np.array_equal(best[1], previous):
                break
        # A candidate must remain supported by a nondegenerate consensus after scoring.
        inlier_design = design[best[1]].reshape(-1, 6)
        singular = np.linalg.svd(inlier_design, compute_uv=False)
        if singular[-1] <= RANK_TOLERANCE * singular[0]:
            return None
    return best


class RegisterLineMatches(Block):
    type_id, title = "inspect.register_line_matches", "Register images from matched lines"
    category = block_type = "Inspection"
    subtype = "Registration"
    description = "Fit a Query-to-Train affine map from partially visible line correspondences."
    inputs = (Port("matches", "data"),)
    outputs = (
        Port("transform", "data", required=False),
        Port("fit", "data"),
        Port("inliers", "number"),
    )
    payload_reference = "matches"
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {
        "ransac_pixels": 2.0,
        "min_inliers": 4,
        "min_inlier_ratio": 0.6,
        "maximum_trials": 512,
        "random_seed": 0,
    }
    parameter_ranges = {
        "ransac_pixels": NumericRange(0.001, 100),
        "min_inliers": NumericRange(MIN_PAIRS, MAX_PAIRS, whole=True),
        "min_inlier_ratio": NumericRange(0, 1),
        "maximum_trials": NumericRange(1, 2048, whole=True),
        "random_seed": NumericRange(0, 2**32 - 1, whole=True),
    }
    parameter_help = {
        "ransac_pixels": "Inclusive maximum perpendicular residual across both images, in pixels.",
        "min_inliers": "Fewest matched lines required to publish a transform.",
        "min_inlier_ratio": "Required inlier fraction of the original match list.",
        "maximum_trials": "Maximum candidate samples considered before consensus refinement.",
        "random_seed": "Seed for reproducible sampling when the candidate count exceeds the limit.",
    }
    input_help = {
        "matches": "Binary line matches, or paired Query and Train endpoints and image sizes.",
    }
    output_help = {
        "transform": "Accepted affine transform from Query to Train. Connect to Warp affine.",
        "fit": "Inlier mask and per-pair residuals for Review feature matches.",
    }

    def process(self, inputs):
        source, target, sizes, contexts = match_geometry(inputs["matches"])
        normals = line_normals(source), line_normals(target)
        p = self.parameters
        count = len(source)
        solution = (
            solve_affine(source, target, normals, sizes, p, self._cancelled)
            if count >= MIN_PAIRS
            else None
        )
        report = {
            "source_image_size": sizes[0],
            "target_image_size": sizes[1],
            "source_context": contexts[0],
            "target_context": contexts[1],
            "inlier_mask": [False] * count,
            "residuals_pixels": [None] * count,
            "inlier_ratio": 0.0,
            "rms_pixels": None,
        }
        accepted, inliers, ratio, transform = False, 0, 0.0, NO_VALUE
        if solution is None:
            if count < MIN_PAIRS:
                reason, message = "too_few_lines", "At least three paired lines are required"
            else:
                reason, message = "degenerate_lines", "No nondegenerate affine line consensus"
        else:
            matrix, mask, error = solution
            inliers = int(mask.sum())
            ratio = inliers / count
            rms = float(np.sqrt(np.mean(error[mask] ** 2)))
            accepted = inliers >= p["min_inliers"] and ratio >= p["min_inlier_ratio"]
            reason = "insufficient_line_consensus"
            message = f"{inliers}/{count} line inliers · RMS {rms:.3g} px"
            report.update(
                inlier_mask=mask.tolist(),
                residuals_pixels=error.tolist(),
                inlier_ratio=ratio,
                rms_pixels=rms,
            )
            if accepted:
                transform = {
                    **report,
                    "model": "image_affine_v1",
                    "source_to_target": np.vstack((matrix, [0, 0, 1])).tolist(),
                }
        return Result(
            {"transform": transform, "fit": report, "inliers": inliers},
            passed=accepted,
            score=ratio,
            message=message,
            fail_reasons=[] if accepted else [{"code": reason, "message": message}],
        )
