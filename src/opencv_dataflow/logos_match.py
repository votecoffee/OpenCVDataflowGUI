"""Spatial verification of visual words with the OpenCV LOGOS matcher."""

import cv2
import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .visual_words import (
    CODEBOOK,
    LIMIT_HELP,
    LIMIT_RANGES,
    LIMITS,
    allowance,
    assignments,
    check_feature_context,
    descriptor_spec,
    read_features,
    read_model,
)

# OpenCV 5.0.0 takes five neighbors per point without checking vector length.
MIN_FEATURES = 6
MAX_CANDIDATES = 20_000


def native_keypoints(features, points, selected, port):
    geometry = features.get("keypoint_geometry")
    if (
        not isinstance(geometry, list)
        or len(geometry) != len(points)
        or any(not isinstance(row, list) or len(row) != 2 for row in geometry)
    ):
        raise ValidationError(
            "Use visual local features with aligned keypoint sizes and angles", port
        )
    try:
        sizes_angles = np.asarray(geometry, dtype=np.float64).reshape(-1, 2)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValidationError("Invalid visual keypoint geometry", port) from exc
    points32 = points.astype(np.float32)
    if (
        not np.isfinite(sizes_angles).all()
        or np.any(points32 >= features["image_size"])
        or not np.all((sizes_angles[:, 0] >= 0.001) & (sizes_angles[:, 0] <= 16384))
        or not np.all((sizes_angles[:, 1] >= 0) & (sizes_angles[:, 1] <= 360))
    ):
        raise ValidationError(
            "Keypoint coordinates, sizes, or angles are outside LOGOS limits", port
        )
    return [
        cv2.KeyPoint(
            float(points32[index, 0]),
            float(points32[index, 1]),
            float(sizes_angles[index, 0]),
            float(sizes_angles[index, 1] % 360),
        )
        for index in selected
    ]


class LogosVisualMatch(Block):
    type_id, title = "inspect.match_logos", "LOGOS visual-word matches"
    category = block_type = "Inspection"
    subtype = "Matching"
    description = "Match visual words whose keypoint orientations and local geometry agree."
    inputs = (Port("query", "data"), Port("train", "data"), Port("model", "data"))
    outputs = (Port("matches", "data"), Port("count", "number"), Port("report", "data"))
    payload_reference = "query"
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {
        "max_word_distance": -1.0,
        "min_matches": 1,
        "max_candidates": MAX_CANDIDATES,
        **LIMITS,
    }
    parameter_ranges = {
        "max_word_distance": NumericRange(-1),
        "min_matches": NumericRange(1, MAX_CANDIDATES, whole=True),
        "max_candidates": NumericRange(1, MAX_CANDIDATES, whole=True),
        **LIMIT_RANGES,
    }
    parameter_help = {
        "max_word_distance": "Inclusive distance to the nearest word in native units. -1 disables.",
        "min_matches": "Require this many spatially supported pairs to pass.",
        "max_candidates": "Cap same-word candidate pairs before calling the native matcher.",
        **LIMIT_HELP,
        "max_work": "Estimated word assignment and spatial verification work.",
    }
    input_help = {
        "query": "Visual local features with positions, sizes, and orientations on the query grid.",
        "train": "Visual local features extracted with the same settings on the reference grid.",
        "model": "A trained visual-word codebook shared by both feature sets.",
    }
    output_help = {
        "matches": "Paired source-grid points and original feature row indices.",
        "count": "Number of spatially supported pairs. A feature can support several pairs.",
        "report": "Vocabulary revision, coverage, unfiltered candidate count, and kept count.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if -1 < float(p["max_word_distance"]) < 0:
            raise ValidationError("Use -1 or a nonnegative distance", "max_word_distance")
        if p["min_matches"] > p["max_candidates"]:
            raise ValidationError(
                "Minimum matches exceeds the candidate limit", "min_matches", "max_candidates"
            )

    def process(self, inputs):
        model = inputs["model"]
        centers = read_model(model)
        if model["model"] != CODEBOOK:
            raise ValidationError("LOGOS requires a visual-word codebook", "model")
        ports = ("query", "train")
        features = [inputs[port] for port in ports]
        contexts = [self.input_payloads[port] for port in ports]
        points, descriptors = [], []
        for value, context, port in zip(features, contexts, ports, strict=True):
            position, rows = read_features(value)
            check_feature_context(value, context)
            if value["extractor"] != model["extractor"]:
                raise ValidationError(
                    "Feature settings differ from the visual-word codebook", port, "model"
                )
            points.append(position)
            descriptors.append(rows)
        p = self.parameters
        assignment_work = sum(rows.size * len(centers) for rows in descriptors)
        assignment_memory = sum(
            rows.nbytes * 4 + len(rows) * len(centers) * 8 for rows in descriptors
        )
        allowance(p, assignment_work, assignment_memory)
        _, _, norm, metric = descriptor_spec(model["extractor"])
        eligible, words = [], []
        limit = float(p["max_word_distance"])
        for rows in descriptors:
            ids, distances = (
                assignments(rows, centers, norm)
                if len(rows)
                else (np.empty(0, np.int32), np.empty(0, np.float64))
            )
            selected = np.flatnonzero(distances <= limit) if limit >= 0 else np.arange(len(ids))
            eligible.append(selected)
            words.append(ids[selected])

        keys = [
            native_keypoints(value, position, selected, port)
            for value, position, selected, port in zip(
                features, points, eligible, ports, strict=True
            )
        ]
        query_count, train_count = map(len, eligible)
        frequencies = [np.bincount(ids, minlength=len(centers)) for ids in words]
        candidates = int(frequencies[0] @ frequencies[1])
        if candidates > p["max_candidates"]:
            raise ValidationError(
                "Too many same-word pairs. Reduce features or use a more selective vocabulary.",
                "max_candidates",
            )
        pairs = []
        status = (
            "insufficient keypoints"
            if min(query_count, train_count) < MIN_FEATURES
            else "no shared words"
        )
        if min(query_count, train_count) >= MIN_FEATURES and candidates:
            native = getattr(getattr(cv2, "xfeatures2d", None), "matchLOGOS", None)
            if native is None:
                raise ValidationError("LOGOS requires OpenCV contrib xfeatures2d")
            neighbor_work = sum(
                count**2 * count.bit_length() for count in (query_count, train_count)
            )
            # Each candidate may check up to 5 × 5 local supports.
            allowance(
                p,
                assignment_work + neighbor_work + query_count * train_count + 25 * candidates,
                assignment_memory + candidates * 512,
            )
            selected = native(*keys, *(ids.tolist() for ids in words))
            pairs = self.describe_matches(selected, eligible, words, descriptors, norm)
            status = "matched" if pairs else "no spatial support"

        data = {
            "query_points": [points[0][row["query_index"]].tolist() for row in pairs],
            "train_points": [points[1][row["train_index"]].tolist() for row in pairs],
            "matches": pairs,
            "query_size": features[0]["image_size"],
            "train_size": features[1]["image_size"],
            "query_context": contexts[0],
            "train_context": contexts[1],
        }
        accepted = len(pairs)
        passed = accepted >= p["min_matches"]
        report = {
            "codebook_revision": model["revision"],
            "metric": metric,
            "query_features": len(points[0]),
            "train_features": len(points[1]),
            "query_assigned": query_count,
            "train_assigned": train_count,
            "candidate_pairs": candidates,
            "kept_pairs": accepted,
            "status": status,
        }
        message = f"{accepted}/{candidates} pairs have spatial support"
        if not pairs:
            message = f"LOGOS: {status}"
        return Result(
            {"matches": data, "count": accepted, "report": report},
            passed=passed,
            message=message,
            fail_reasons=[]
            if passed
            else [
                {
                    "code": "too_few_logos_matches",
                    "message": f"{message}. Requires {p['min_matches']} pairs.",
                }
            ],
        )

    @staticmethod
    def describe_matches(matches, eligible, words, descriptors, norm):
        output = []
        for match in sorted(matches, key=lambda value: (value.queryIdx, value.trainIdx)):
            qi, ti = match.queryIdx, match.trainIdx
            if not (0 <= qi < len(eligible[0]) and 0 <= ti < len(eligible[1])):
                raise ValidationError("LOGOS returned an invalid keypoint index")
            if words[0][qi] != words[1][ti]:
                raise ValidationError("LOGOS returned a pair with different visual words")
            query, train = int(eligible[0][qi]), int(eligible[1][ti])
            output.append(
                {
                    "query_index": query,
                    "train_index": train,
                    "word_id": int(words[0][qi]),
                    "distance": cv2.norm(descriptors[0][query], descriptors[1][train], norm),
                }
            )
        return output
