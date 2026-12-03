"""Seeded OpenCV perceptual color texture signatures and patch comparisons."""

import math

import cv2
import numpy as np

from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_box, graphic_circle
from .images import image_format
from .parameter_validation import NumericRange, ValidationError
from .segmentation import bgr8
from .selection import selection_mask

MODEL = "pct_signature_v1"
FEATURES = ("x", "y", "lab_l", "lab_a", "lab_b", "contrast", "entropy")
DISTANCES = {
    "l0.25": "L0_25",
    "l0.5": "L0_5",
    "l1": "L1",
    "l2": "L2",
    "squared l2": "L2SQUARED",
    "l5": "L5",
    "chebyshev": "L_INFINITY",
}
POWERS = {"l0.25": 0.25, "l0.5": 0.5, "l1": 1, "l2": 2, "squared l2": 2, "l5": 5}
CLUSTER_DISTANCES = {
    **{name: code for name, code in DISTANCES.items() if name != "chebyshev"},
    "native l-infinity": "L_INFINITY",
}
SIMILARITIES = ("heuristic", "gaussian", "minus")
DISTRIBUTIONS = ("uniform", "stratified", "center weighted")
MAX_PIXELS = 2_097_152
MAX_CLUSTERS = 128
MAX_FEATURE_VALUE = 30_000
MAX_DROP_THRESHOLD = float(np.nextafter(np.float32(1), np.float32(0)))


def pct_factory(name):
    module = getattr(cv2, "xfeatures2d", None)
    factory = getattr(module, name, None)
    if factory is None:
        raise ValidationError("PCT texture signatures require OpenCV contrib xfeatures2d")
    return module, factory


def feature_vector(value, key, minimum):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != len(FEATURES)
        or any(type(item) not in (int, float) or not minimum <= item <= 10 for item in value)
    ):
        raise ValidationError(
            f"Expected seven values in [{minimum}, 10] in x, y, L, a, b, contrast, entropy order",
            key,
        )
    return list(value)


def choose_pixels(mask, shape, count, distribution, rng):
    height, width = shape
    eligible = None if mask is None else np.flatnonzero(mask)
    available = height * width if eligible is None else len(eligible)
    count = min(count, available)
    if distribution == "stratified":
        edges = np.arange(count + 1) * available // count
        ranks = rng.integers(edges[:-1], edges[1:])
    else:
        probabilities = None
        if distribution == "center weighted":
            y, x = np.divmod(np.arange(available) if eligible is None else eligible, width)
            radius2 = ((x + 0.5) / width - 0.5) ** 2 + ((y + 0.5) / height - 0.5) ** 2
            probabilities = np.exp(-radius2 / (2 * 0.22**2))
            probabilities /= probabilities.sum()
        ranks = rng.choice(available, count, replace=False, p=probabilities)
    indexes = ranks if eligible is None else eligible[ranks]
    y, x = np.divmod(indexes, width)
    return np.column_stack(((x + 0.5) / width, (y + 0.5) / height)).astype(np.float32)


def signature_rows(rows, name):
    if (
        isinstance(rows, np.ndarray)
        and rows.ndim == 0
        or not isinstance(rows, (list, tuple, np.ndarray))
        or not 1 <= len(rows) <= MAX_CLUSTERS
    ):
        raise ValidationError(f"Expected 1 to {MAX_CLUSTERS} PCT centroids", name)
    try:
        rows = np.array(rows, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError("PCT centroids must contain finite numbers", name) from exc
    if (
        rows.shape != (len(rows), 1 + len(FEATURES))
        or not np.isfinite(rows).all()
        or np.max(np.abs(rows[:, 1:])) > MAX_FEATURE_VALUE
        or np.min(rows[:, 0]) < 0
        or np.max(rows[:, 0]) > 1
        or not rows[:, 0].any()
    ):
        raise ValidationError("Invalid PCT centroid weights or features", name)
    return rows


class PctSignature(Block):
    type_id, title = "inspect.pct_signature", "PCT texture signature"
    category, subtype = "Inspection", "Texture"
    description = "Summarize position, color, contrast, and entropy with a seeded OpenCV signature."
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("image"), Port("signature", "data"), Port("count", "number"))
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {
        "sample_count": 800,
        "sampling": "uniform",
        "seed": 0,
        "initial_seeds": 32,
        "max_clusters": 32,
        "iterations": 10,
        "cluster_min_size": 2,
        "joining_distance": 0.2,
        "drop_threshold": 0.0,
        "cluster_distance": "l2",
        "window_radius": 3,
        "grayscale_bits": 4,
        "feature_weights": [1.0] * 7,
        "feature_offsets": [0.0] * 7,
    }
    parameter_choices = {"sampling": DISTRIBUTIONS, "cluster_distance": tuple(CLUSTER_DISTANCES)}
    parameter_ranges = {
        "sample_count": NumericRange(1, 4096, whole=True),
        "seed": NumericRange(0, 2**32 - 1, whole=True),
        "initial_seeds": NumericRange(1, MAX_CLUSTERS, whole=True),
        "max_clusters": NumericRange(1, MAX_CLUSTERS, whole=True),
        "iterations": NumericRange(1, 30, whole=True),
        "cluster_min_size": NumericRange(0, 4096, whole=True),
        "joining_distance": NumericRange(0, 64),
        "drop_threshold": NumericRange(0, MAX_DROP_THRESHOLD),
        "window_radius": NumericRange(0, 32, whole=True),
        "grayscale_bits": NumericRange(1, 8, whole=True),
    }
    parameter_help = {
        "sample_count": "Maximum distinct pixel centers to sample in the selected patch.",
        "sampling": "Uniform, one per raster stratum, or weighted toward the crop center.",
        "seed": "Reproduce sampled pixel centers and the initial cluster seeds.",
        "initial_seeds": "Distinct sampled points used as initial centroids.",
        "max_clusters": "Keep up to this many centroids, preferring larger clusters.",
        "iterations": "Number of native clustering passes.",
        "cluster_min_size": "Drop clusters at or below this count times the pass number.",
        "joining_distance": "Join centroids at or below this weighted feature distance.",
        "drop_threshold": "Drop clusters at or below this weight. Keep the threshold below 1.",
        "cluster_distance": "Native centroid distance. OpenCV L-infinity uses signed gaps.",
        "window_radius": "Radius of the native contrast and entropy neighborhood in pixels.",
        "grayscale_bits": "Gray-level quantization for texture statistics.",
        "feature_weights": "Weights for x, y, L, a, b, contrast, entropy. Zero disables a feature.",
        "feature_offsets": "Offsets for x, y, L, a, b, contrast, entropy after weighting.",
    }
    input_help = {
        "image": "Nonempty 8-bit grayscale or RGB/BGR(A) image. Alpha is ignored for sampling.",
        "mask": "Sample only texture neighborhoods that fit within the selected pixels.",
        "region": "Crop to the region bounds and intersect it with the optional mask.",
    }
    output_help = {
        "image": "Original source image and optional source-grid centroid overlay.",
        "signature": "Portable PCT centroids with feature and sampling settings.",
        "count": "Number of retained centroids.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["initial_seeds"] > p["sample_count"]:
            raise ValidationError(
                "Initial seeds cannot exceed sample count", "initial_seeds", "sample_count"
            )
        weights = feature_vector(p["feature_weights"], "feature_weights", 0)
        if not any(weights):
            raise ValidationError("Enable at least one PCT feature", "feature_weights")
        feature_vector(p["feature_offsets"], "feature_offsets", -10)

    def process(self, inputs):
        source = inputs["image"]
        height, width = source.shape[:2]
        if height * width > MAX_PIXELS:
            raise ValidationError("PCT allows up to 2.1 million source pixels", "image")
        if min(height, width) < 2 or image_format(source) not in {
            "gray",
            "bgr",
            "rgb",
            "bgra",
            "rgba",
        }:
            raise ValidationError(
                "Use an 8-bit grayscale or RGB/BGR(A) image at least 2 × 2", "image"
            )

        selection = selection_mask(inputs, source)
        x, y, width, height = (
            (0, 0, width, height) if selection is None else cv2.boundingRect(selection)
        )
        if min(width, height) < 2:
            raise ValidationError(
                "PCT selection must cover a patch at least 2 × 2", "mask", "region"
            )
        p = self.parameters
        radius, bits = int(p["window_radius"]), int(p["grayscale_bits"])
        seeds, iterations = int(p["initial_seeds"]), int(p["iterations"])
        kernel_width = 2 * radius + 2
        eligible = None
        if selection is not None:
            cropped = selection[y : y + height, x : x + width]
            # The native footprint extends one extra pixel on the right and bottom.
            eligible = cv2.erode(
                cropped,
                np.ones((kernel_width, kernel_width), np.uint8),
                anchor=(radius, radius),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=255,
            )
        available = width * height if eligible is None else cv2.countNonZero(eligible)
        count = min(int(p["sample_count"]), available)
        if count < seeds:
            raise ValidationError(
                "Too few complete neighborhoods for the initial seeds. "
                "Enlarge the selection or reduce the radius or initial seeds.",
                "mask",
                "region",
                "window_radius",
                "initial_seeds",
            )
        work = count * (kernel_width**2 + (1 << bits) ** 2 + 7 * seeds * iterations)
        if work > 180_000_000:
            raise ValidationError(
                "PCT exceeds the work limit. Reduce samples, bits, radius, seeds, or iterations.",
                "sample_count",
                "grayscale_bits",
                "window_radius",
                "initial_seeds",
                "iterations",
            )
        rng = np.random.default_rng(int(p["seed"]))
        points = choose_pixels(eligible, (height, width), count, p["sampling"], rng)
        indexes = rng.choice(count, seeds, replace=False).tolist()
        image = bgr8(source[y : y + height, x : x + width])
        module, create = pct_factory("PCTSignatures_create")
        native = create(points, indexes)
        native.setWindowRadius(radius)
        native.setGrayscaleBits(bits)
        native.setIterationCount(iterations)
        native.setMaxClustersCount(int(p["max_clusters"]))
        native.setClusterMinSize(int(p["cluster_min_size"]))
        native.setJoiningDistance(float(p["joining_distance"]))
        native.setDropThreshold(float(p["drop_threshold"]))
        native.setDistanceFunction(
            getattr(module, "PCTSignatures_" + CLUSTER_DISTANCES[p["cluster_distance"]])
        )
        weights, offsets = p["feature_weights"], p["feature_offsets"]
        native.setWeights([1.0, *weights])
        native.setTranslations([0.0, *offsets])
        rows = signature_rows(native.computeSignature(np.ascontiguousarray(image)), "signature")
        signature = {
            "model": MODEL,
            "features": list(FEATURES),
            "centroids": rows.tolist(),
            "settings": {
                **{key: p[key] for key in self.defaults},
                "feature_weights": list(weights),
                "feature_offsets": list(offsets),
                "window_radius": radius,
                "grayscale_bits": bits,
            },
            "patch_xywh": [x, y, width, height],
            "sample_count": count,
            "eligible_pixels": available,
        }
        drawings = {}
        if self.generate_graphics:
            objects = [graphic_box(x, y, width, height, (0, 215, 255))]
            if weights[0] >= 1e-5 and weights[1] >= 1e-5:
                for mass, cx, cy, *_ in rows:
                    px = np.clip((cx - offsets[0]) / weights[0] * width, 0, width - 1)
                    py = np.clip((cy - offsets[1]) / weights[1] * height, 0, height - 1)
                    objects.append(
                        graphic_circle(x + px, y + py, 2 + 4 * mass, (255, 220, 0), thickness=2)
                    )
            drawings["PCT centroids"] = GraphicDrawing(tuple(objects))
        return Result(
            {"image": source, "signature": signature, "count": len(rows)},
            drawings=drawings,
            message=f"{len(rows)} centroids from {count} samples",
        )


def read_signature(value, name):
    if (
        not isinstance(value, dict)
        or value.get("model") != MODEL
        or value.get("features") != list(FEATURES)
    ):
        raise ValidationError("Connect a PCT texture signature", name)
    settings = value.get("settings")
    if not isinstance(settings, dict):
        raise ValidationError("Missing PCT feature settings", name)
    weights = feature_vector(settings.get("feature_weights"), name, 0)
    offsets = feature_vector(settings.get("feature_offsets"), name, -10)
    radius, bits = settings.get("window_radius"), settings.get("grayscale_bits")
    if (
        not any(weights)
        or type(radius) is not int
        or not 0 <= radius <= 32
        or type(bits) is not int
        or not 1 <= bits <= 8
    ):
        raise ValidationError("Invalid PCT texture settings", name)
    basis = (weights, offsets, radius, bits)
    return signature_rows(value.get("centroids"), name), basis


def double_sqfd(reference, sample, distance, similarity, alpha):
    points = np.concatenate((reference[:, 1:], sample[:, 1:]))
    diff = np.abs(points[:, None, :] - points[None, :, :])
    if distance == "chebyshev":
        gaps = np.max(diff, axis=2)
    else:
        power = POWERS[distance]
        gaps = np.sum(diff**power, axis=2)
        if distance != "squared l2":
            gaps **= 1 / power
    if similarity == "heuristic":
        kernel = 1 / (alpha + gaps)
    elif similarity == "gaussian":
        kernel = np.exp(-alpha * gaps**2)
    else:
        kernel = -gaps
    mass = np.concatenate((reference[:, 0], -sample[:, 0]))
    terms = (mass[:, None] * mass[None, :]) * kernel
    squared = math.fsum(terms.flat)
    tolerance = 16 * np.finfo(np.float64).eps * np.abs(terms).sum()
    if squared < -tolerance:
        raise ValidationError(
            "These distance, similarity, and weight settings produced a negative squared distance. "
            "Try L2 with heuristic similarity and unit-sum weights.",
            "distance_function",
            "similarity",
            "weight_mode",
        )
    return math.sqrt(max(0.0, squared))


class PctSignatureDistance(Block):
    type_id, title = "inspect.pct_sqfd", "PCT signature distance"
    category, subtype = "Inspection", "Texture"
    description = "Compare sample and reference textures with signature quadratic form distance."
    inputs = (Port("reference", "data"), Port("sample", "data"))
    outputs = (Port("distance", "number"), Port("report", "data"))
    payload_reference = "sample"
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {
        "distance_function": "l2",
        "similarity": "heuristic",
        "similarity_parameter": 1.0,
        "weight_mode": "unit sum",
        "check_distance": False,
        "maximum_distance": 0.1,
    }
    parameter_choices = {
        "distance_function": tuple(DISTANCES),
        "similarity": SIMILARITIES,
        "weight_mode": ("unit sum", "native"),
    }
    parameter_ranges = {
        "similarity_parameter": NumericRange(1e-6, 1e6),
        "maximum_distance": NumericRange(0),
    }
    parameter_help = {
        "distance_function": "Centroid distance. Chebyshev uses the maximum absolute gap.",
        "similarity": "Kernel applied to the centroid distance.",
        "similarity_parameter": "Positive alpha for the heuristic and Gaussian kernels.",
        "weight_mode": "Normalize to unit mass or keep OpenCV's max-normalized weights.",
        "check_distance": "Judge the inspection against the inclusive maximum distance.",
        "maximum_distance": "Set the limit from representative normal and defective samples.",
    }
    output_help = {
        "distance": "Finite SQFD. Smaller distances indicate more similar patches.",
        "report": "Distance settings, cluster counts, calculation method, and limit.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["check_distance"]) is not bool:
            raise ValidationError("Expected an on or off setting", "check_distance")

    def process(self, inputs):
        p = self.parameters
        reference, first_basis = read_signature(inputs["reference"], "reference")
        sample, second_basis = read_signature(inputs["sample"], "sample")
        if first_basis != second_basis:
            raise ValidationError(
                "Reference and sample must use the same feature weights, offsets, bits, and radius",
                "reference",
                "sample",
            )
        if p["weight_mode"] == "unit sum":
            for rows in (reference, sample):
                rows[:, 0] /= rows[:, 0].sum()
        distance, kernel, alpha = (
            p["distance_function"],
            p["similarity"],
            float(p["similarity_parameter"]),
        )
        value = self.native_distance(reference, sample, distance, kernel, alpha)
        method = "opencv"
        if value is None:
            value = double_sqfd(reference, sample, distance, kernel, alpha)
            method = "float64"
        limit = float(p["maximum_distance"]) if p["check_distance"] else None
        passed = limit is None or value <= limit
        report = {
            "reference_clusters": len(reference),
            "sample_clusters": len(sample),
            "distance_function": distance,
            "similarity": kernel,
            "similarity_parameter": alpha,
            "weight_mode": p["weight_mode"],
            "method": method,
            "maximum_distance": limit,
        }
        return Result(
            {"distance": value, "report": report},
            passed=passed,
            message=f"PCT distance {value:.6g}",
            fail_reasons=[]
            if passed
            else [
                {
                    "code": "pct_distance_above_limit",
                    "message": f"PCT distance {value:.6g} exceeds {limit:.6g}",
                }
            ],
        )

    @staticmethod
    def native_distance(reference, sample, distance, kernel, alpha):
        # OpenCV 5.0.0's L-infinity uses signed differences and is asymmetric.
        if distance == "chebyshev":
            return None
        module, create = pct_factory("PCTSignaturesSQFD_create")
        native = create(
            getattr(module, "PCTSignatures_" + DISTANCES[distance]),
            getattr(module, "PCTSignatures_" + kernel.upper()),
            alpha,
        )
        value = native.computeQuadraticFormDistance(
            reference.astype(np.float32), sample.astype(np.float32)
        )
        scale = 1.0
        if kernel == "heuristic":
            scale = 1 / alpha
        elif kernel == "minus":
            spans = np.ptp(np.concatenate((reference[:, 1:], sample[:, 1:])), axis=0)
            power = POWERS[distance]
            scale = float(np.sum(spans**power))
            if distance != "squared l2":
                scale **= 1 / power
        mass = max(reference[:, 0].sum(), sample[:, 0].sum())
        # Re-evaluate small distances when native single-precision subtraction
        # can lose their significance.
        near_zero = mass * math.sqrt(
            4 * max(len(reference), len(sample)) * np.finfo(np.float32).eps * scale
        )
        return value if math.isfinite(value) and value > near_zero else None
