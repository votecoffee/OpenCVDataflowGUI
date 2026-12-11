"""Copyable background, optical-flow, tracking and reference-image sequences."""

import copy
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import lk_pyramid
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .image_assets import decode_image, encode_image
from .images import ImageArray, image_format, opencv_image
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .processing import finite, gray_image, integer
from .selection import contains
from .sequence import (
    SEQUENCE_CHOICES,
    SEQUENCE_DEFAULTS,
    SEQUENCE_HELP,
    SequenceBlock,
    SequenceStep,
)


def learning(inputs):
    value = inputs.get("learn", True)
    if type(value) is not bool:
        raise ValueError("Learn input must be boolean")
    return value


def same_encoding(image, source):
    return ImageArray(image, image_format(source))


class BackgroundSequence(SequenceBlock):
    type_id, title = "sequence.background", "Running background subtraction"
    data_outputs = (Port("mask"), Port("background"), Port("foreground"))
    inputs = (*SequenceBlock.inputs, Port("learn", "data", required=False))
    defaults = {
        **SEQUENCE_DEFAULTS,
        "warmup": 5,
        "method": "absolute",
        "learning_rate": 0.05,
        "threshold": 20.0,
        "deviations": 3.0,
        "minimum_variance": 4.0,
        "learn_foreground": False,
        "stable_activations": 0,
        "max_foreground_fraction": 0.05,
    }
    parameter_choices = {**SEQUENCE_CHOICES, "method": ("absolute", "variance")}
    parameter_help = {
        **SEQUENCE_HELP,
        "learning_rate": "(0,1]; full-frame learning during warmup.",
        "stable_activations": "Optional consecutive low-foreground frames before readiness.",
        "learn_foreground": "After warmup, allow foreground pixels into the background model.",
    }

    def estimate_state_bytes(self, image):
        return image.size * 8 + 4096

    def step(self, inputs, state, mask):
        original = inputs["image"]
        image = opencv_image(original)
        if image.dtype not in (np.uint8, np.uint16, np.float32):
            raise ValueError("Background subtraction supports uint8, uint16 and float32")
        image = image.astype(np.float32)
        p = self.parameters
        rate = finite(p["learning_rate"], "Learning rate", 0)
        threshold = finite(p["threshold"], "Threshold", 0)
        deviations = finite(p["deviations"], "Deviations", 0)
        minimum = finite(p["minimum_variance"], "Minimum variance", 0)
        stable_required = integer(p["stable_activations"], "Stable activations", 0, 10000)
        fraction = finite(p["max_foreground_fraction"], "Foreground fraction", 0)
        if not 0 < rate <= 1 or minimum <= 0 or fraction > 1:
            raise ValueError("Invalid background learning, variance or stability settings")
        learn = learning(inputs)
        if "mean" not in state:
            if not learn:
                return SequenceStep(
                    dict.fromkeys(self.flow_primary, None),
                    False,
                    False,
                    {"reason": "learning_disabled"},
                )
            state["mean"] = image.copy()
            state["variance"] = np.full(image.shape, minimum, np.float32)
        delta = image - state["mean"]
        limit = (
            threshold
            if p["method"] == "absolute"
            else np.maximum(threshold, deviations * np.sqrt(state["variance"]))
        )
        changed = np.abs(delta) > limit
        changed = np.any(changed, axis=2) if changed.ndim == 3 else changed
        raw_mask = changed.astype(np.uint8) * 255
        observed = raw_mask != 0 if mask is None else (raw_mask != 0) & (mask != 0)
        selected_count = raw_mask.size if mask is None else np.count_nonzero(mask)
        foreground_fraction = np.count_nonzero(observed) / max(1, selected_count)
        state["stable"] = state.get("stable", 0) + 1 if foreground_fraction <= fraction else 0
        if learn:
            update_mask = (
                None
                if state["learning"] < int(p["warmup"]) or p["learn_foreground"]
                else cv2.bitwise_not(raw_mask)
            )
            cv2.accumulateWeighted(delta * delta, state["variance"], rate, mask=update_mask)
            np.maximum(state["variance"], minimum, out=state["variance"])
            cv2.accumulateWeighted(image, state["mean"], rate, mask=update_mask)
        if not np.isfinite(state["mean"]).all() or not np.isfinite(state["variance"]).all():
            raise ValueError("Background statistics overflowed; rescale input samples")
        visible_mask = raw_mask.copy()
        if mask is not None:
            visible_mask[mask == 0] = 0
        background = state["mean"]
        if np.issubdtype(original.dtype, np.integer):
            background = np.clip(
                np.rint(background), np.iinfo(original.dtype).min, np.iinfo(original.dtype).max
            )
        background = background.astype(original.dtype)
        # The model is canonical BGR/BGRA; retain correct encoding on output.
        encoding = "gray" if background.ndim == 2 else "bgra" if background.shape[2] == 4 else "bgr"
        foreground = np.asarray(original).copy()
        foreground[visible_mask == 0] = 0
        return SequenceStep(
            {
                "mask": ImageArray(visible_mask, "gray"),
                "background": ImageArray(background, encoding),
                "foreground": same_encoding(foreground, original),
            },
            state.get("stable", 0) >= stable_required,
            learn,
            {
                "foreground_fraction": foreground_fraction,
                "stable_activations": state.get("stable", 0),
            },
            {"learning foreground": ImageArray(visible_mask, "gray")},
        )


@dataclass
class DenseFlow:
    vectors: np.ndarray
    metadata: dict = field(default_factory=dict)

    def describe(self):
        magnitude = np.linalg.norm(self.vectors, axis=2)
        return {
            "model": "dense_flow_v1",
            "shape": list(self.vectors.shape),
            "dtype": str(self.vectors.dtype),
            "mean_magnitude": float(magnitude.mean()),
            "max_magnitude": float(magnitude.max()),
            "coordinates": "previous image grid; displacement previous-to-current, local pixels",
        }


def _flow_consistency(
    forward, backward, selection, tolerance, forward_support=None, backward_support=None
):
    height, width = forward.shape[:2]
    x = forward[..., 0] + np.arange(width, dtype=np.float32)
    y = forward[..., 1] + np.arange(height, dtype=np.float32)[:, None]
    inside = (0 <= x) & (x <= width - 1) & (0 <= y) & (y <= height - 1)
    selected = inside.size
    if selection is not None:
        inside &= selection != 0
        selected = int(np.count_nonzero(selection))
    if forward_support is not None:
        inside &= forward_support
    if backward_support is not None:
        supported = cv2.remap(
            backward_support.astype(np.float32), x, y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        inside &= supported >= 1
    returned = cv2.remap(backward, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    returned += forward
    error = cv2.magnitude(returned[..., 0], returned[..., 1])
    error[~inside] = np.nan
    consistent = inside & (error <= tolerance)
    report = {
        "selected": selected,
        "evaluable": int(np.count_nonzero(inside)),
        "consistent": int(np.count_nonzero(consistent)),
        "tolerance_pixels": tolerance,
    }
    return ImageArray(consistent.astype(np.uint8) * 255, "gray"), ImageArray(error, "gray"), report


class _DenseFlowSequence(SequenceBlock, ABC):
    data_outputs = (
        Port("flow", "any"),
        Port("magnitude"),
        Port("angle"),
        Port("visualization"),
        Port("consistency_mask", required=False, visual_type="region"),
        Port("consistency_error", required=False),
    )
    defaults = {
        **SEQUENCE_DEFAULTS,
        "max_gap_ms": 1000.0,
        "visual_max_motion": 10.0,
        "consistency_tolerance": 0.0,
    }
    parameter_ranges = {"consistency_tolerance": NumericRange(0)}
    parameter_help = {
        **SEQUENCE_HELP,
        "consistency_tolerance": "Maximum round-trip error in pixels. Zero disables the check.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs.remove("consistency_mask")
        self.exposed_outputs.remove("consistency_error")

    @abstractmethod
    def flow_calculator(self, shape):
        """Return a callable that produces dense vectors and an optional support mask."""

    def working_image(self, image):
        return gray_image(image, (np.uint8,))

    def step(self, inputs, state, mask):
        current = np.ascontiguousarray(self.working_image(inputs["image"]))
        p = self.parameters
        visual = finite(p["visual_max_motion"], "Visual motion scale", 0)
        if visual <= 0:
            raise ValidationError("Visual motion scale must be positive", "visual_max_motion")
        height, width = current.shape[:2]
        calculate = self.flow_calculator(current.shape)
        previous = state.get("previous")
        state["previous"] = current.copy()
        if previous is None:
            return SequenceStep(
                dict.fromkeys(self.flow_primary, None),
                False,
                True,
                {"reason": "needs_previous_image"},
            )
        tolerance = float(p["consistency_tolerance"])
        if tolerance and (max(height, width) >= 32767 or height * width > 16_777_216):
            raise ValidationError(
                "Flow consistency is limited to 16,777,216 pixels and 32,766 per axis",
                "consistency_tolerance",
            )
        initial_mode = p.get("initial_flow")
        warm_start = initial_mode in ("previous", "advected_previous")
        initial = state.get("flow") if warm_start else None
        if initial is not None:
            if initial_mode == "advected_previous":
                # Approximate the prior field on this pair's reference grid with a backward sample.
                map_xy = -initial
                map_xy[..., 0] += np.arange(width, dtype=np.float32)
                map_xy[..., 1] += np.arange(height, dtype=np.float32)[:, None]
                initial = cv2.remap(initial, map_xy, None, cv2.INTER_LINEAR)
            else:
                initial = initial.copy()
        flow, support = calculate(previous, current, initial)
        if not np.isfinite(flow).all():
            raise ValueError("Optical flow produced nonfinite vectors")
        state["flow"] = flow.copy() if warm_start else None
        consistent, error = NO_VALUE, NO_VALUE
        details = {}
        if tolerance:
            backward, backward_support = calculate(current, previous, None)
            if not np.isfinite(backward).all():
                raise ValueError("Backward optical flow produced nonfinite vectors")
            consistent, error, details["consistency"] = _flow_consistency(
                flow, backward, mask, tolerance, support, backward_support
            )
        extra_outputs = {}
        if support is not None:
            if mask is not None:
                support &= mask != 0
            extra_outputs["support_mask"] = ImageArray(support.astype(np.uint8) * 255, "gray")
        if mask is not None:
            flow[mask == 0] = 0
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
        hsv = np.zeros((height, width, 3), np.uint8)
        hsv[..., 0] = np.rint(angle / 2).astype(np.uint8) % 180
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(magnitude * 255 / visual, 0, 255).astype(np.uint8)
        view = ImageArray(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), "bgr")
        field = DenseFlow(flow, copy.deepcopy(self.input_payloads["image"]))
        return SequenceStep(
            {
                "flow": field,
                "magnitude": ImageArray(magnitude, "gray"),
                "angle": ImageArray(angle, "gray"),
                "visualization": view,
                "consistency_mask": consistent,
                "consistency_error": error,
                **extra_outputs,
            },
            graphics={"flow preview": view},
            details={**details, "coordinates": field.describe()["coordinates"]},
        )


def farneback_calculator(p):
    scale = finite(p["pyramid_scale"], "Pyramid scale", 0)
    sigma = finite(p["poly_sigma"], "Polynomial sigma", 0)
    levels = integer(p["levels"], "Pyramid levels", 1, 8)
    window = integer(p["window"], "Window", 3, 255, odd=True)
    iterations = integer(p["iterations"], "Iterations", 1, 100)
    if not 0 < scale < 1 or sigma <= 0:
        raise ValueError("Invalid Farneback scale or sigma")

    def calculate(previous, gray, initial):
        flags = cv2.OPTFLOW_FARNEBACK_GAUSSIAN if p["gaussian_window"] else 0
        if initial is not None:
            flags |= cv2.OPTFLOW_USE_INITIAL_FLOW
        flow = cv2.calcOpticalFlowFarneback(
            previous,
            gray,
            initial,
            scale,
            levels,
            window,
            iterations,
            int(p["poly_n"]),
            sigma,
            flags,
        )
        return flow, None

    return calculate


class FarnebackSequence(_DenseFlowSequence):
    type_id, title = "sequence.farneback", "Farneback optical flow"
    defaults = {
        **_DenseFlowSequence.defaults,
        "pyramid_scale": 0.5,
        "levels": 3,
        "window": 15,
        "iterations": 3,
        "poly_n": "5",
        "poly_sigma": 1.2,
        "gaussian_window": False,
        "initial_flow": "none",
    }
    parameter_choices = {
        **SEQUENCE_CHOICES,
        "poly_n": ("5", "7"),
        "initial_flow": ("none", "previous"),
    }
    parameter_help = {
        **_DenseFlowSequence.parameter_help,
        "visual_max_motion": "Pixels mapped to full brightness; raw vectors are unchanged.",
    }

    def flow_calculator(self, shape):
        return farneback_calculator(self.parameters)


class DISSequence(_DenseFlowSequence):
    type_id, title = "sequence.dis", "DIS optical flow"
    presets = {
        "ultrafast": cv2.DISOpticalFlow_PRESET_ULTRAFAST,
        "fast": cv2.DISOpticalFlow_PRESET_FAST,
        "medium": cv2.DISOpticalFlow_PRESET_MEDIUM,
    }
    defaults = {
        **_DenseFlowSequence.defaults,
        "preset": "fast",
        "initial_flow": "none",
        "finest_scale": -1,
        "coarsest_scale": -1,
        "patch_size": 0,
        "patch_stride": 0,
        "gradient_iterations": 0,
        "mean_normalization": True,
        "spatial_propagation": True,
        "refinement_iterations": -1,
        "refinement_alpha": 20.0,
        "refinement_delta": 5.0,
        "refinement_gamma": 10.0,
        "refinement_epsilon": 0.01,
    }
    parameter_choices = {
        **SEQUENCE_CHOICES,
        "preset": tuple(presets),
        "initial_flow": ("none", "previous", "advected_previous"),
    }
    parameter_ranges = {
        **_DenseFlowSequence.parameter_ranges,
        "visual_max_motion": NumericRange(1e-6),
        "finest_scale": NumericRange(-1, 9, whole=True),
        "coarsest_scale": NumericRange(-1, 9, whole=True),
        "patch_size": NumericRange(4, 64, whole=True, zero_allowed=True),
        "patch_stride": NumericRange(0, 63, whole=True),
        "gradient_iterations": NumericRange(0, 1000, whole=True),
        "refinement_iterations": NumericRange(-1, 1000, whole=True),
        "refinement_alpha": NumericRange(1e-6, 1e6),
        "refinement_delta": NumericRange(0, 1e6),
        "refinement_gamma": NumericRange(0, 1e6),
        "refinement_epsilon": NumericRange(1e-6, 1e6),
    }
    parameter_help = {
        **_DenseFlowSequence.parameter_help,
        "preset": "OpenCV preset for the search and refinement defaults.",
        "initial_flow": (
            "Previous reuses the preceding unmasked vectors at the same pixel coordinates. "
            "Advected previous carries them into the next pair's reference grid first."
        ),
        "visual_max_motion": "Pixels mapped to full brightness. Vectors retain pixel units.",
        "finest_scale": "-1 uses the preset, reduced for small images. Zero uses full resolution.",
        "coarsest_scale": "-1 selects the coarsest level that fits the input and OpenCV limits.",
        "patch_size": "Square matching patch in level pixels. Zero uses the preset.",
        "patch_stride": "Distance between patches. Zero uses the preset.",
        "gradient_iterations": "Maximum inverse-search iterations. Zero uses the preset.",
        "mean_normalization": "Normalize patch brightness before comparing image patches.",
        "spatial_propagation": "Use nearby flow vectors as candidates during patch search.",
        "refinement_iterations": "-1 uses the preset. Zero disables variational refinement.",
        "refinement_alpha": "Variational refinement smoothness weight.",
        "refinement_delta": "Variational refinement brightness-constancy weight.",
        "refinement_gamma": "Variational refinement gradient-constancy weight.",
        "refinement_epsilon": "Variational refinement robust penalty offset.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        patch = p["patch_size"] or 8
        stride = p["patch_stride"] or (3 if p["preset"] == "medium" else 4)
        if stride >= patch:
            raise ValidationError(
                "Patch stride must be smaller than patch size", "patch_stride", "patch_size"
            )
        if 0 <= p["coarsest_scale"] < p["finest_scale"]:
            raise ValidationError(
                "Coarsest scale must be at least finest scale", "coarsest_scale", "finest_scale"
            )

    def flow_calculator(self, shape):
        p = self.parameters
        if p["initial_flow"] == "advected_previous" and max(shape) >= 32767:
            raise ValidationError(
                "Advected previous flow requires at most 32,766 pixels per axis",
                "initial_flow",
            )
        solver = cv2.DISOpticalFlow.create(self.presets[p["preset"]])
        patch = int(p["patch_size"]) or solver.getPatchSize()
        if min(shape) < patch or max(shape) < 2 * patch:
            raise ValidationError(
                "DIS requires both dimensions to fit the patch and one to fit two patches",
                "patch_size",
            )
        # OpenCV also bounds the search by displacement and the size of its refinement pyramid.
        displacement_limit = int(math.log2(max(shape) / (4 * patch)) + 0.5)
        patch_limit = (min(shape) // patch).bit_length() - 1
        possible = min(9, displacement_limit, patch_limit)
        coarsest = possible if p["coarsest_scale"] == -1 else int(p["coarsest_scale"])
        finest = int(p["finest_scale"])
        if finest == -1:
            finest = min(solver.getFinestScale(), coarsest)
        if not 0 <= finest <= coarsest <= possible:
            raise ValidationError(
                "DIS pyramid scales are too large for the image and patch size",
                "finest_scale", "coarsest_scale", "patch_size",
            )
        solver.setPatchSize(patch)
        solver.setPatchStride(int(p["patch_stride"]) or solver.getPatchStride())
        solver.setCoarsestScale(coarsest)
        solver.setFinestScale(finest)
        solver.setGradientDescentIterations(
            int(p["gradient_iterations"]) or solver.getGradientDescentIterations()
        )
        solver.setUseMeanNormalization(p["mean_normalization"])
        solver.setUseSpatialPropagation(p["spatial_propagation"])
        if p["refinement_iterations"] != -1:
            solver.setVariationalRefinementIterations(int(p["refinement_iterations"]))
        solver.setVariationalRefinementAlpha(float(p["refinement_alpha"]))
        solver.setVariationalRefinementDelta(float(p["refinement_delta"]))
        solver.setVariationalRefinementGamma(float(p["refinement_gamma"]))
        solver.setVariationalRefinementEpsilon(float(p["refinement_epsilon"]))
        def calculate(previous, gray, initial):
            return solver.calc(previous, gray, initial), None

        return calculate


class LKGridFlowSequence(_DenseFlowSequence):
    type_id, title = "sequence.lk_grid_flow", "Dense-grid Lucas–Kanade optical flow"
    data_outputs = (
        *_DenseFlowSequence.data_outputs,
        Port("support_mask", visual_type="region"),
    )
    defaults = {
        **_DenseFlowSequence.defaults,
        "grid_step": 8,
        "window": 21,
        "levels": 3,
        "iterations": 30,
        "epsilon": 0.01,
        "min_eigenvalue": 1e-4,
        "minimum_support": 0.5,
    }
    parameter_ranges = {
        **_DenseFlowSequence.parameter_ranges,
        "visual_max_motion": NumericRange(1e-6),
        "grid_step": NumericRange(2, 512, whole=True),
        "window": NumericRange(3, 255, whole=True, odd=True),
        "levels": NumericRange(0, 8, whole=True),
        "iterations": NumericRange(1, 100, whole=True),
        "epsilon": NumericRange(1e-6, 1),
        "min_eigenvalue": NumericRange(0, 1),
        "minimum_support": NumericRange(1e-6, 1),
    }
    parameter_help = {
        **_DenseFlowSequence.parameter_help,
        "grid_step": "Approximate spacing between tracked nodes in pixels.",
        "levels": "Highest Lucas–Kanade pyramid level. Zero uses the original grid only.",
        "min_eigenvalue": "OpenCV threshold for accepting a trackable image patch.",
        "minimum_support": "Minimum bilinear weight contributed by valid tracks at a pixel.",
    }

    def flow_calculator(self, shape):
        height, width = shape
        p = self.parameters
        step = int(p["grid_step"])
        if min(shape) <= step:
            raise ValidationError("Each image dimension must exceed the grid spacing", "grid_step")
        rows, cols = 1 + (height - 1) // step, 1 + (width - 1) // step
        if max(shape) >= 32767 or height * width > 16_777_216 or rows * cols > 500_000:
            raise ValidationError(
                "Dense-grid flow is limited to 16,777,216 pixels and 500,000 tracked nodes"
            )
        x = np.linspace(0, width - 1, cols, dtype=np.float32)
        y = np.linspace(0, height - 1, rows, dtype=np.float32)
        nodes = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 1, 2)
        window = (int(p["window"]),) * 2
        criteria = (
            cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
            int(p["iterations"]),
            float(p["epsilon"]),
        )
        minimum_support = float(p["minimum_support"])

        def calculate(previous, gray, _initial):
            matched, status, _ = cv2.calcOpticalFlowPyrLK(
                previous,
                gray,
                nodes,
                None,
                winSize=window,
                maxLevel=int(p["levels"]),
                criteria=criteria,
                minEigThreshold=float(p["min_eigenvalue"]),
            )
            if status is None or matched is None:
                raise ValidationError("Dense-grid flow found no trackable points")
            xy = matched.reshape(-1, 2)
            valid = (
                status.reshape(-1).astype(bool)
                & np.isfinite(xy).all(axis=1)
                & ((xy >= 0) & (xy <= [width - 1, height - 1])).all(axis=1)
            )
            if not valid.any():
                raise ValidationError("Dense-grid flow found no trackable points")

            # Interpolate displacement and valid-track weights together, so holes in the
            # sparse grid do not contribute zero displacement to neighboring estimates.
            samples = np.zeros((len(nodes), 3), np.float32)
            samples[valid, :2] = xy[valid] - nodes[valid, 0]
            samples[valid, 2] = 1
            xmap = np.broadcast_to(np.linspace(0, cols - 1, width, dtype=np.float32), shape)
            ymap = np.broadcast_to(
                np.linspace(0, rows - 1, height, dtype=np.float32)[:, None], shape
            )
            field = cv2.remap(samples.reshape(rows, cols, 3), xmap, ymap, cv2.INTER_LINEAR)
            weights = field[..., 2]
            support = weights >= minimum_support
            flow = np.zeros((*shape, 2), np.float32)
            np.divide(
                field[..., :2],
                weights[..., None],
                out=flow,
                where=support[..., None],
            )
            return flow, support

        return calculate


class TrackPointsSequence(SequenceBlock):
    type_id, title = "sequence.track_points", "Track points (Lucas-Kanade)"
    data_outputs = (Port("tracks", "data"), Port("overlay"))
    defaults = {
        **SEQUENCE_DEFAULTS,
        "max_gap_ms": 1000.0,
        "max_points": 200,
        "quality": 0.01,
        "min_distance": 7.0,
        "block_size": 7,
        "gradient_size": "3",
        "harris": False,
        "harris_k": 0.04,
        "window": 21,
        "max_level": 3,
        "pyramid_backend": "direct",
        "iterations": 30,
        "epsilon": 0.01,
        "min_eigenvalue": 0.0001,
        "error_metric": "patch",
        "max_error": 30.0,
        "fb_tolerance": 1.0,
        "fb_distance": "euclidean",
        "reseed_below": 50,
        "reseed_interval": 0,
        "trail_length": 1,
        "min_tracks": 3,
        "min_track_age": 2,
    }
    parameter_choices = {
        **SEQUENCE_CHOICES,
        "gradient_size": ("3", "5", "7"),
        "error_metric": ("patch", "min_eigenvalue"),
        "pyramid_backend": ("direct", "native_cache"),
        "fb_distance": ("euclidean", "max_axis"),
    }
    parameter_ranges = {
        "reseed_interval": NumericRange(0, 10000, whole=True),
        "trail_length": NumericRange(1, 120, whole=True),
    }
    parameter_help = {
        **SEQUENCE_HELP,
        "fb_tolerance": "Forward/backward pixel tolerance; 0 disables the backward check.",
        "fb_distance": "Euclidean distance or the largest absolute x/y round-trip error.",
        "max_error": "Patch-error limit; not applied when requesting minimum eigenvalues.",
        "pyramid_backend": "Reuse image and derivative pyramids with a local OpenCV bridge.",
        "reseed_below": (
            "Refill below this count in count-based mode. "
            "An empty tracker always seeds in that mode."
        ),
        "reseed_interval": (
            "Seed on frame 0 and every N frames per stream. "
            "Zero uses the point-count threshold."
        ),
        "trail_length": (
            "Positions per active track, oldest to newest. "
            "One draws only the current point."
        ),
    }

    def extra_context(self, inputs):
        if self.parameters["pyramid_backend"] == "native_cache":
            return lk_pyramid.prepare_bridge()
        return super().extra_context(inputs)

    def _pyramid_settings(self):
        return (
            integer(self.parameters["window"], "Tracking window", 3, 255, odd=True),
            integer(self.parameters["max_level"], "Maximum pyramid level", 0, 8),
        )

    def estimate_state_bytes(self, image):
        if self.parameters["pyramid_backend"] == "native_cache":
            return lk_pyramid.padded_bytes(image.shape, *self._pyramid_settings())
        return super().estimate_state_bytes(image)

    def state_bytes(self, states):
        return super().state_bytes(states) + sum(
            pyramid.nbytes
            for state in states.values()
            if (pyramid := state.get("pyramid")) is not None
        )

    def step(self, inputs, state, mask):
        gray = gray_image(inputs["image"], (np.uint8,))
        p = self.parameters
        maximum = integer(p["max_points"], "Maximum points", 1, 5000)
        minimum = integer(p["min_tracks"], "Minimum tracks", 1, maximum)
        age_min = integer(p["min_track_age"], "Minimum track age", 2, 10000)
        reseed = integer(p["reseed_below"], "Reseed threshold", 0, maximum)
        reseed_interval = integer(p["reseed_interval"], "Reseed interval", 0, 10000)
        trail_length = integer(p["trail_length"], "Trail length", 1, 120)
        quality = finite(p["quality"], "Quality", 0)
        distance = finite(p["min_distance"], "Minimum distance", 0)
        block = integer(p["block_size"], "Corner block size", 3, 63, odd=True)
        harris_k = finite(p["harris_k"], "Harris k", 0)
        window, level = self._pyramid_settings()
        iterations = integer(p["iterations"], "Iterations", 1, 1000)
        epsilon = finite(p["epsilon"], "Epsilon", 0)
        eigen = finite(p["min_eigenvalue"], "Minimum eigenvalue", 0)
        error_max = finite(p["max_error"], "Maximum error", 0)
        fb = finite(p["fb_tolerance"], "Forward/backward tolerance", 0)
        fb_order = np.inf if p["fb_distance"] == "max_axis" else None
        if not 0 < quality <= 1 or epsilon <= 0:
            raise ValueError("Invalid tracking quality or epsilon")
        records, lost, positions, ids, ages = [], [], [], [], []
        cached = p["pyramid_backend"] == "native_cache"
        points = state.get("points")
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, iterations, epsilon)
        flags = cv2.OPTFLOW_LK_GET_MIN_EIGENVALS if p["error_metric"] == "min_eigenvalue" else 0
        if cached:
            previous = state.get("pyramid")
            current = lk_pyramid.Pyramid(gray, window, level, lk_pyramid.bridge_path())
        else:
            previous = state.get("previous")
            current = gray

        def track(source, target, positions, metric=0):
            if cached:
                return source.track(target, positions, criteria, metric, eigen)
            return cv2.calcOpticalFlowPyrLK(
                source, target, positions, None, winSize=(window, window),
                maxLevel=level, criteria=criteria, flags=metric, minEigThreshold=eigen,
            )

        if previous is not None and points is not None and len(points):
            found, valid, errors = track(previous, current, points, flags)
            if found is None:
                lost.extend(state["ids"])
            else:
                backward = backward_valid = None
                if fb:
                    backward, backward_valid, _ = track(current, previous, found)
                for index, point in enumerate(found.reshape(-1, 2)):
                    old = points[index, 0]
                    error = float(errors[index, 0]) if errors is not None else float("inf")
                    fb_error = (
                        float(np.linalg.norm(backward[index, 0] - old, ord=fb_order))
                        if backward is not None
                        else 0.0
                    )
                    ok = bool(valid[index, 0]) and np.isfinite(point).all() and np.isfinite(error)
                    ok = ok and (error <= error_max if not flags else error >= eigen)
                    ok = ok and (
                        not fb
                        or (
                            backward is not None
                            and bool(backward_valid[index, 0])
                            and fb_error <= fb
                        )
                    )
                    ok = (
                        ok
                        and 0 <= point[0] < gray.shape[1]
                        and 0 <= point[1] < gray.shape[0]
                        and contains(mask, point)
                    )
                    if not ok:
                        lost.append(state["ids"][index])
                        continue
                    age = state["ages"][index] + 1
                    ident = state["ids"][index]
                    positions.append(point.tolist())
                    ids.append(ident)
                    ages.append(age)
                    records.append(
                        {
                            "id": ident,
                            "point": point.tolist(),
                            "previous_point": old.tolist(),
                            "displacement": (point - old).tolist(),
                            "age": age,
                            "error": error,
                            "fb_error": fb_error,
                        }
                    )
        reseed_due = (
            state["activations"] % reseed_interval == 0
            if reseed_interval
            else len(positions) < reseed or not positions
        )
        if reseed_due and len(positions) < maximum:
            seed_mask = np.full(gray.shape, 255, np.uint8) if mask is None else mask.copy()
            for point in positions:
                cv2.circle(
                    seed_mask,
                    tuple(np.rint(point).astype(int)),
                    max(1, int(np.ceil(distance))),
                    0,
                    -1,
                )
            new = cv2.goodFeaturesToTrack(
                gray,
                maximum - len(positions),
                quality,
                distance,
                mask=seed_mask,
                blockSize=block,
                gradientSize=int(p["gradient_size"]),
                useHarrisDetector=p["harris"],
                k=harris_k,
            )
            for point in [] if new is None else new.reshape(-1, 2):
                state["next_id"] = state.get("next_id", 0) + 1
                ident = f"{state['generation']}:{state['next_id']}"
                positions.append(point.tolist())
                ids.append(ident)
                ages.append(1)
        if cached:
            state["pyramid"] = current
        else:
            state["previous"] = gray.copy()
        state.update(
            points=np.asarray(positions, np.float32).reshape(-1, 1, 2),
            ids=ids,
            ages=ages,
        )
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        previous_trails = state.get("trails", {})
        trails = {}
        trail_objects = []
        for ident, point, age in zip(ids, positions, ages):
            color = (40, 220, 70) if age >= age_min else (40, 180, 240)
            if trail_length > 1:
                path = np.asarray([point], dtype=np.float32)
                prior = previous_trails.get(ident)
                if prior is not None:
                    path = np.concatenate((prior[1 - trail_length:], path))
                    if self.generate_graphics:
                        trail_objects.append(graphic_object("polyline", path, color, thickness=1))
                trails[ident] = path
            cv2.circle(
                overlay,
                tuple(np.rint(point).astype(int)),
                3,
                color,
                1,
            )
        mature = [record for record in records if record["age"] >= age_min]
        if trail_length > 1:
            state["trails"] = trails
            for record in mature:
                record["trail"] = trails[record["id"]].tolist()
        if trail_objects:
            identity = np.eye(3)
            for trail in trail_objects:
                draw_object(overlay, trail, identity)
        output = {
            "model": "point_tracks_v1",
            "items": mature,
            "lost_ids": lost,
            "generation": state["generation"],
            "coordinates": "current image, local pixels",
        }
        return SequenceStep(
            {"tracks": output, "overlay": ImageArray(overlay, "bgr")},
            len(mature) >= minimum,
            True,
            {
                "tracked": len(mature),
                "active_points": len(positions),
                **(
                    {
                        "pyramid_backend": "native_cache",
                        "pyramid_bytes": current.nbytes,
                    }
                    if cached else {}
                ),
                "reseeded": len(positions) - len(records),
                "reason": "ready" if len(mature) >= minimum else "insufficient_tracks",
            },
            {"tracking preview": ImageArray(overlay, "bgr")},
            drawings=(
                {"track trails": GraphicDrawing(tuple(trail_objects))} if trail_objects else {}
            ),
        )


class ImageMemory(SequenceBlock):
    type_id, title, subtype = (
        "sequence.image_memory",
        "Image memory / trained reference",
        "Image memory",
    )
    supports_reference_training = True
    inputs = (
        *SequenceBlock.inputs,
        Port("learn", "data", required=False),
        Port("reference", "data", required=False),
    )
    data_outputs = (Port("reference"), Port("difference"), Port("image"))
    defaults = {
        **SEQUENCE_DEFAULTS,
        "warmup": 3,
        "mode": "mean",
        "freeze_after_warmup": True,
        "reference_context": "strict",
    }
    parameter_choices = {
        **SEQUENCE_CHOICES,
        "mode": ("first", "latest", "mean"),
        "reference_context": ("strict", "shape_only"),
    }
    parameter_help = {
        **SEQUENCE_HELP,
        "reference_context": "Strict checks grid/recipe; shape_only permits reuse.",
        "freeze_after_warmup": "Keep learned image after readiness; disable to keep learning.",
    }

    def __init__(self, **kwargs):
        self.trained_image = None
        super().__init__(**kwargs)

    def estimate_state_bytes(self, image):
        return (image.size * 8 if self.parameters["mode"] == "mean" else image.nbytes) + 4096

    def train_reference(self, image):
        asset = encode_image(image)
        decode_image(asset)
        self.trained_image = asset
        self.reset_runtime()
        self.clear_result()
        return copy.deepcopy(asset)

    def serialize_extra(self):
        return {"trained_image": copy.deepcopy(self.trained_image)} if self.trained_image else {}

    def restore_extra(self, data):
        if data.get("trained_image") is not None:
            decode_image(data["trained_image"])
            self.trained_image = copy.deepcopy(data["trained_image"])

    def extra_context(self, inputs):
        asset = inputs.get("reference", self.trained_image)
        if asset is not None:
            decode_image(asset, load=False)
        return asset["id"] if asset else None

    def step(self, inputs, state, mask):
        source = inputs["image"]
        image = np.asarray(source)
        asset = inputs.get("reference", self.trained_image)
        if "memory" not in state and asset is not None:
            reference_image = decode_image(asset)
            if (
                reference_image.shape != image.shape
                or reference_image.dtype != image.dtype
                or image_format(reference_image) != image_format(source)
            ):
                raise ValueError("Trained reference shape/depth/encoding differs from input")
            if self.parameters["reference_context"] == "strict":
                context = copy.deepcopy(asset["context"])
                bound = self.input_payloads.get("reference", {}).get("recipe_ref")
                if bound:
                    context["recipe_ref"] = bound
                if any(self.input_payloads["image"].get(k) != v for k, v in context.items()):
                    raise ValueError(
                        "Trained reference grid/recipe differs from input; "
                        "explicitly choose shape_only to reuse"
                    )
            state.update(
                memory=np.asarray(reference_image).copy(),
                samples=1,
                seeded=True,
                reference_id=asset["id"],
            )
        learn = learning(inputs)
        frozen = self.parameters["freeze_after_warmup"] and (
            state.get("seeded") or state["learning"] >= int(self.parameters["warmup"])
        )
        update = learn and not frozen
        if update:
            mode = self.parameters["mode"]
            if "memory" not in state or mode == "latest":
                state["memory"] = image.astype(np.float64) if mode == "mean" else image.copy()
                state["samples"] = 1
            elif mode == "mean":
                state["samples"] += 1
                state["memory"] = state["memory"].astype(np.float64)
                state["memory"] += (image.astype(np.float64) - state["memory"]) / state["samples"]
            if mode != "first" or "reference_ticket" not in state:
                state["reference_ticket"] = copy.deepcopy(
                    self.input_payloads["image"].get("ticket")
                )
        if "memory" not in state:
            return SequenceStep(
                dict.fromkeys(self.flow_primary, None),
                False,
                False,
                {"reason": "learning_disabled"},
            )
        if not np.isfinite(state["memory"]).all():
            raise ValueError("Reference accumulation overflowed; rescale input samples")
        reference_image = state["memory"]
        if np.issubdtype(image.dtype, np.integer):
            reference_image = np.clip(
                np.rint(reference_image), np.iinfo(image.dtype).min, np.iinfo(image.dtype).max
            )
        reference_image = reference_image.astype(image.dtype)
        difference = cv2.absdiff(image, reference_image)
        if mask is not None:
            difference[mask == 0] = 0
        return SequenceStep(
            {
                "reference": same_encoding(reference_image, source),
                "difference": same_encoding(difference, source),
                "image": source,
            },
            True,
            update,
            {
                "samples": state.get("samples", 0),
                "reference_id": state.get("reference_id"),
                "reference_ticket": state.get("reference_ticket"),
            },
            {"reference preview": same_encoding(reference_image, source)},
        )


class SequenceDemo(Block):
    type_id, title, category = "input.sequence_demo", "Sequence demo frames", "Input"
    block_type, subtype = "Input", "Synthetic"
    outputs = (Port("image"),)
    defaults = {"stationary_frames": 5, "step_pixels": 2}

    def reset_runtime(self):
        self.index = 0

    def copy_runtime_from(self, other):
        self.index = getattr(other, "index", 0)

    def process(self, inputs):
        stationary = integer(self.parameters["stationary_frames"], "Stationary frames", 0, 10000)
        step = integer(self.parameters["step_pixels"], "Step pixels", 1, 20)
        self.index = getattr(self, "index", 0) + 1
        image = np.random.default_rng(17).integers(20, 80, (128, 176), dtype=np.uint8)
        x = 20 + (max(0, self.index - stationary) * step) % 110
        patch = np.random.default_rng(34).integers(120, 256, (32, 32), dtype=np.uint8)
        image[45:77, x : x + 32] = patch
        return Result({"image": image}, message=f"Synthetic frame {self.index}")


SEQUENCE_BLOCKS = (
    BackgroundSequence,
    FarnebackSequence,
    DISSequence,
    LKGridFlowSequence,
    TrackPointsSequence,
    ImageMemory,
    SequenceDemo,
)
