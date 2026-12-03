"""Bounded 2D snakes and Chan–Vese segmentation with editable initialization."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_object
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .processing import image_value
from .result_graphics import ACCEPTED
from .selection import region_size, selection_mask
from .skimage_labels import _segmentation_module
from .tickets import ticket_key

_MAX_POINTS = 512
_MAX_PIXELS = 2_100_000
_MAX_LEVEL_SET_WORK = 75_000_000
_REGION = Port("region", "data", required=False, visual_type="region", required_when_connected=True)


def _image_samples(image):
    rows, columns = image.shape[:2]
    if min(rows, columns) < 3 or max(rows, columns) > 8192 or rows * columns > _MAX_PIXELS:
        raise ValidationError("Use a 2D grid with axes of 3–8192 and at most 2.1M pixels")
    samples = image_value(image)
    if np.max(np.abs(samples.astype(np.float64))) > 1e12:
        raise ValidationError("Intensities must be within ±1e12")
    return samples


def _color_samples(source, samples):
    if samples.ndim == 2:
        return samples
    encoding = image_format(source)
    if encoding not in ("rgb", "rgba", "bgr", "bgra"):
        raise ValidationError("Convert HSV/Lab to RGB or extract a channel first")
    return samples[..., :3]


def _luminance(source, samples):
    if samples.ndim == 2:
        return samples
    weights = (0.299, 0.587, 0.114)
    if image_format(source).startswith("bgr"):
        weights = weights[::-1]
    return np.einsum("ijk,k->ij", samples, weights)


def _boundary_drawing(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # Bound display complexity on high-frequency checkerboard-like results.
    largest = sorted(contours, key=cv2.contourArea, reverse=True)[:128]
    return GraphicDrawing(
        tuple(
            graphic_object("polyline", points.reshape(-1, 2), ACCEPTED, closed=True)
            for points in largest
        )
    )


def _check_initializer(block, inputs, name, *, pixel_grid=False):
    if pixel_grid:
        return
    image_payload = block.input_payloads["image"]
    seed_payload = block.input_payloads[name]
    value = inputs[name]
    if name == "region" and isinstance(value, dict) and value.get("coordinate_context"):
        seed_payload = {**seed_payload, "spatial": value["coordinate_context"]}
    size = list(inputs["image"].shape[1::-1])
    message = f"Initial {name.replace('_', ' ')} must use the image coordinate frame"
    if seed_payload.get("spatial", {}).get("image_size", size) != size:
        raise ValidationError(message)
    try:
        require_same_frame(
            (ValuePacket(inputs["image"], image_payload), ValuePacket(value, seed_payload)),
            message=message,
        )
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    first, second = image_payload.get("ticket"), seed_payload.get("ticket")
    if first is not None and second is not None and ticket_key(first) != ticket_key(second):
        raise ValidationError(f"Initial {name.replace('_', ' ')} belongs to a different ticket")


def _region_outline(region, shape, sample_count):
    try:
        if region_size(region) != shape[1::-1] or region.get("invert", False):
            raise ValueError("The initial outline needs a non-inverted region on the image grid")
        kind = region["shape"]
        if kind == "polygon":
            return region["vertices"]
        if kind == "circle":
            center = np.asarray(region["center"], dtype=float)
            radius = NumericRange(1e-6, 8192).check(region["radius"], "Circle radius")
            theta = np.linspace(0, 2 * np.pi, sample_count or 96, endpoint=False)
            return center + radius * np.column_stack((np.cos(theta), np.sin(theta)))
        if kind == "rectangle":
            x, y, width, height = np.asarray(region["rectangle"], dtype=float)
            if min(width, height) <= 1:
                raise ValueError("The initial rectangle needs width and height above one pixel")
            right, bottom = x + width - 1, y + height - 1
            return [[x, y], [right, y], [right, bottom], [x, bottom]]
        raise ValueError("Initial region must be a polygon, circle or rectangle")
    except (TypeError, ValueError, KeyError) as exc:
        raise ValidationError(f"Invalid initial region. {exc}") from exc


def _snake_points(value, shape, closed, sample_count):
    minimum = 3 if closed else 4
    if (
        not isinstance(value, (list, tuple, np.ndarray))
        or (isinstance(value, np.ndarray) and value.ndim == 0)
        or not minimum <= len(value) <= _MAX_POINTS + 1
    ):
        raise ValidationError("Initial points must be an ordered list of up to 512 [x,y] pairs")
    try:
        points = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Initial points must be finite [x,y] pairs") from exc
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValidationError("Initial points must be finite [x,y] pairs")
    if np.any(points < 0) or np.any(points > np.asarray(shape[1::-1]) - 1):
        raise ValidationError("Every initial point must be inside the image grid")
    if closed and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if not minimum <= len(points) <= _MAX_POINTS or len(np.unique(points, axis=0)) != len(points):
        raise ValidationError(f"Use {minimum} to 512 distinct initial points")
    if closed and cv2.contourArea(points.astype(np.float32)) <= 1e-6:
        raise ValidationError("Initial closed outline must enclose a nonzero area")
    if sample_count:
        path = np.vstack((points, points[0])) if closed else points
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        arc = np.r_[0.0, lengths.cumsum()]
        positions = np.linspace(0, arc[-1], sample_count, endpoint=not closed)
        points = np.column_stack([np.interp(positions, arc, axis) for axis in path.T])
    return points


class ActiveContour(Block):
    type_id, title = "skimage.active_contour", "Active contour (snake)"
    category = block_type = "Image processing"
    subtype = "Segmentation"
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True
    inputs = (
        Port("image"),
        Port("points", "data", required=False, required_when_connected=True),
        _REGION,
    )
    outputs = (
        Port("image"),
        Port("points", "data"),
        Port("mask", required=False, visual_type="mask"),
        Port("info", "data"),
    )
    defaults = {
        "alpha": 0.01,
        "beta": 0.1,
        "w_line": 0.0,
        "w_edge": 1.0,
        "gamma": 0.01,
        "max_px_move": 1.0,
        "max_num_iter": 250,
        "convergence": 0.1,
        "boundary_condition": "periodic",
        "samples": 96,
    }
    parameter_choices = {
        "boundary_condition": (
            "periodic",
            "free",
            "fixed",
            "free-fixed",
            "fixed-free",
            "fixed-fixed",
            "free-free",
        ),
    }
    parameter_ranges = {
        "alpha": NumericRange(0, 1000),
        "beta": NumericRange(0, 1000),
        "w_line": NumericRange(-1000, 1000),
        "w_edge": NumericRange(-1000, 1000),
        "gamma": NumericRange(1e-9, 1000),
        "max_px_move": NumericRange(1e-6, 32),
        "max_num_iter": NumericRange(1, 2500, whole=True),
        "convergence": NumericRange(0, 32),
        "samples": NumericRange(0, _MAX_POINTS, whole=True),
    }
    parameter_help = {
        "alpha": "Tension. Larger values favor a shorter curve.",
        "beta": "Bending penalty. Larger values favor a smoother curve.",
        "w_line": "Intensity attraction. Positive favors bright pixels and negative favors dark.",
        "w_edge": "Edge weight. Positive attracts the curve to edges and negative repels it.",
        "gamma": "Time discretization in the native snake solver.",
        "max_px_move": "Maximum per-axis vertex movement in a solver step, in pixels.",
        "max_num_iter": "Maximum solver iterations.",
        "convergence": "Native displacement tolerance in pixels.",
        "boundary_condition": "Periodic closes the curve. Other choices control open endpoints.",
        "samples": "Equal arc-length vertex count. Use 0 to keep input vertices. Circles use 96 "
        "vertices when this is 0.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A). Color uses all three intensity channels without alpha.",
        "points": "Ordered [x,y] pixel coordinates. Wire points or an editable Shape Region.",
        "region": "A rectangle, circle or polygon on this image. Use Periodic for a region.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        minimum = 3 if p["boundary_condition"] == "periodic" else 4
        if 0 < p["samples"] < minimum:
            raise ValidationError(f"Use 0 or at least {minimum} samples", "samples")

    def process(self, inputs):
        p, source = self.parameters, inputs["image"]
        samples = _color_samples(source, _image_samples(source))
        closed = p["boundary_condition"] == "periodic"
        seeds = [name for name in ("points", "region") if name in inputs]
        if len(seeds) != 1:
            raise ValidationError("Connect exactly one initializer, points or region")
        name = seeds[0]
        _check_initializer(self, inputs, name)
        seed = inputs[name]
        if name == "region":
            if not closed:
                raise ValidationError(
                    "A region needs Periodic boundary; use points for an open curve"
                )
            seed = _region_outline(seed, source.shape, int(p["samples"]))
        points = _snake_points(seed, source.shape, closed, int(p["samples"]))
        if p["max_num_iter"] * len(points) ** 2 > 150_000_000:
            raise ValidationError(
                "Reduce samples or iterations to stay within the snake work limit"
            )
        native = {key: p[key] for key in self.defaults if key != "samples"}
        native["max_num_iter"] = int(native["max_num_iter"])
        refined = _segmentation_module().active_contour(samples, points[:, ::-1], **native)[:, ::-1]
        if not np.isfinite(refined).all() or np.max(np.abs(refined)) > 1_000_000:
            raise ValidationError(
                "The contour diverged. Try a smaller step or different starting path"
            )
        mask = NO_VALUE
        if closed:
            mask = np.zeros(source.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [np.rint(refined * 256).astype(np.int32)], 255, shift=8)
        info = {
            "closed": closed,
            "vertex_count": len(refined),
            "mean_displacement_pixels": float(np.linalg.norm(refined - points, axis=1).mean()),
            "foreground_pixels": int(np.count_nonzero(mask)) if closed else None,
        }
        drawings = {}
        if self.generate_graphics:
            drawings["initial"] = GraphicDrawing(
                (graphic_object("polyline", points, (30, 180, 255), closed=closed),)
            )
            drawings["refined"] = GraphicDrawing(
                (graphic_object("polyline", refined, ACCEPTED, closed=closed),)
            )
        return Result(
            {"image": source, "points": refined.tolist(), "mask": mask, "info": info},
            drawings=drawings,
            message=f"Refined {len(refined)} {'closed' if closed else 'open'} contour vertices",
        )


class ChanVese(Block):
    type_id, title = "skimage.chan_vese", "Chan–Vese segmentation"
    category = block_type = "Image processing"
    subtype = "Segmentation"
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True
    inputs = (
        Port("image"),
        Port("mask", required=False, visual_type="mask", required_when_connected=True),
        _REGION,
        Port("level_set", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("mask", visual_type="mask"),
        Port("level_set", required=False),
        Port("energy", "data", required=False),
        Port("info", "data"),
    )
    defaults = {
        "mu": 0.25,
        "lambda1": 1.0,
        "lambda2": 1.0,
        "tol": 0.001,
        "max_num_iter": 250,
        "dt": 0.5,
        "initializer": "checkerboard",
        "seed_alignment": "same_frame",
        "diagnostics": False,
    }
    parameter_choices = {
        "initializer": ("checkerboard", "disk", "small disk"),
        "seed_alignment": ("same_frame", "pixel_grid"),
    }
    parameter_ranges = {
        "mu": NumericRange(0, 1000),
        "lambda1": NumericRange(0, 1000),
        "lambda2": NumericRange(0, 1000),
        "tol": NumericRange(0, 1),
        "max_num_iter": NumericRange(1, 1000, whole=True),
        "dt": NumericRange(1e-6, 10),
    }
    parameter_help = {
        "mu": "Contour-length penalty. Increase for smoother, simpler outlines.",
        "lambda1": "Weight on the fit of pixels inside the contour.",
        "lambda2": "Weight on the fit of pixels outside the contour.",
        "tol": "Stop when RMS change in the level set is within this tolerance.",
        "max_num_iter": "Maximum solver iterations. Work is bounded by grid size times iterations.",
        "dt": "Time step. Larger values can move the border faster but may be unstable.",
        "initializer": "Built-in initial shape when neither seed input is wired.",
        "seed_alignment": "Pixel grid accepts a separately loaded, pixel-aligned mask or signed "
        "level set. A region always uses the source coordinate frame.",
        "diagnostics": "Emit the final signed level set and the native per-iteration energy trace.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A) intensity image. Color uses luminance without alpha.",
        "mask": "Initial interior as a uint8 mask. Intersects a wired region.",
        "region": "Editable initial interior, not a limit on the final segmentation.",
        "level_set": "Optional signed float32/float64 initial field. Positive is inside. "
        "Use instead of a mask or region.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs = ["image", "mask", "info"]

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not (p["lambda1"] or p["lambda2"]):
            raise ValidationError(
                "At least one region weight must be positive", "lambda1", "lambda2"
            )
        if type(p["diagnostics"]) is not bool:
            raise ValidationError("Diagnostics must be on or off", "diagnostics")

    def _initial_level_set(self, inputs):
        source = inputs["image"]
        pixel_grid = self.parameters["seed_alignment"] == "pixel_grid"
        seeds = [name for name in ("level_set", "mask", "region") if name in inputs]
        for name in seeds:
            _check_initializer(self, inputs, name, pixel_grid=pixel_grid and name != "region")
        if "level_set" in inputs:
            if len(seeds) > 1:
                raise ValidationError("Use a signed level set or mask/region, not both")
            field = inputs["level_set"]
            if field.shape != source.shape[:2] or field.dtype not in (np.float32, np.float64):
                raise ValidationError(
                    "Initial level set needs a matched 2D float32 or float64 grid"
                )
            if not np.isfinite(field).all() or np.max(np.abs(field)) > 1e6:
                raise ValidationError("Initial level set values must be finite and within ±1e6")
            if not np.any(field > 0) or not np.any(field < 0):
                raise ValidationError("Initial level set needs both positive and negative samples")
            return np.asarray(field, dtype=np.float64), "level_set"
        mask = selection_mask(inputs, source, match_mask_frame=not pixel_grid)
        if mask is None:
            choice = self.parameters["initializer"]
            return choice, choice
        inside = mask != 0
        if not inside.any() or inside.all():
            raise ValidationError("Initial mask or region needs inside and outside pixels")
        return distance_transform_edt(inside) - distance_transform_edt(~inside), "+".join(seeds)

    def process(self, inputs):
        p, source = self.parameters, inputs["image"]
        samples = _luminance(source, _color_samples(source, _image_samples(source)))
        max_iterations = int(p["max_num_iter"])
        if samples.size * max_iterations > _MAX_LEVEL_SET_WORK:
            raise ValidationError(
                "Reduce image size or maximum iterations to fit the level-set work limit"
            )
        initial, initialization = self._initial_level_set(inputs)
        mask, field, energy = _segmentation_module().chan_vese(
            samples.astype(np.float64, copy=False),
            mu=p["mu"],
            lambda1=p["lambda1"],
            lambda2=p["lambda2"],
            tol=p["tol"],
            max_num_iter=max_iterations,
            dt=p["dt"],
            init_level_set=initial,
            extended_output=True,
        )
        if not np.isfinite(field).all() or not np.isfinite(energy).all():
            raise ValidationError("The level set diverged. Try a smaller time step")
        mask = mask.astype(np.uint8) * 255
        info = {
            "initializer": initialization,
            "iterations": len(energy),
            "foreground_pixels": int(np.count_nonzero(mask)),
            "reached_iteration_limit": len(energy) == max_iterations,
        }
        drawings = {"boundary": _boundary_drawing(mask)} if self.generate_graphics else {}
        return Result(
            {
                "image": source,
                "mask": mask,
                "level_set": ImageArray(field, "gray") if p["diagnostics"] else NO_VALUE,
                "energy": [float(value) for value in energy] if p["diagnostics"] else NO_VALUE,
                "info": info,
            },
            drawings=drawings,
            message=f"{info['foreground_pixels']} foreground pixels in {len(energy)} iterations",
        )
