"""Triangulated landmark registration with reusable destination-to-source maps."""

import hashlib
import json
import math

import cv2
import numpy as np
from scipy.spatial import QhullError

from .core import Port, Result
from .graphics_layers import GraphicDrawing, graphic_circle
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import ValuePacket, check_spatial, frame, require_same_frame
from .processing import ImageTool, finite, image_value
from .registration import INTERPOLATION
from .remap_maps import COORDINATE_MAP_TAG
from .result_graphics import ACCEPTED
from .skimage_regions import INSTALL
from .thin_plate_spline import pixel_points, point_error

_MAX_AXIS = 8192
_MAX_PIXELS = 2_097_152
_MAX_CONTROLS = 128
_MAX_TRIANGLE_CHECKS = 128_000_000
_INVALID_DONOR = -8.0  # Outside the largest supported interpolation kernel.
_PIXEL_TOLERANCE = 1e-6


def _controls(values, size, field):
    points = pixel_points(values, size, field, 3, _MAX_CONTROLS)
    if (points > np.asarray(size) - 1).any() or len(np.unique(points, axis=0)) != len(points):
        raise ValidationError("Use distinct control points inside the pixel-center grid", field)
    return points


def _estimate(target, source):
    try:
        from skimage.transform import PiecewiseAffineTransform
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    fields = ("source_points", "target_points")
    try:
        # Fit on the destination grid so the tessellation agrees with the pull sampler.
        pull = PiecewiseAffineTransform.from_estimate(target, source)
    except QhullError as exc:
        raise ValidationError(
            "Control points must span two dimensions in each grid", *fields
        ) from exc
    if not pull:
        raise ValidationError(
            "A control triangle cannot be fitted. Spread the points apart", *fields
        )
    matrices = np.asarray([affine.params[:2, :2] for affine in pull.affines])
    if not np.isfinite(matrices).all() or np.any(np.linalg.cond(matrices) > 1e6):
        raise ValidationError("Control points create an ill-conditioned triangle", *fields)
    signs = np.linalg.det(matrices) > 0
    if not np.all(signs == signs[0]):
        raise ValidationError("Control pairs create triangles with mixed orientations", *fields)
    fit = point_error(pull(target), source)
    if not fit["max_pixels"] <= _PIXEL_TOLERANCE:
        raise ValidationError("Control fit is unstable. Spread the points farther apart", *fields)
    return pull, fit


def _sample_maps(pull, source_size, output_size):
    width, height = output_size
    if width * height * len(pull.affines) > _MAX_TRIANGLE_CHECKS:
        raise ValidationError(
            "Piecewise affine work limit exceeded. Reduce output size or controls"
        )
    last_center = np.asarray(source_size) - 1
    maps = np.full((2, height, width), _INVALID_DONOR, dtype=np.float32)
    valid = np.zeros((height, width), dtype=bool)
    rows = max(1, 32768 // width)
    for start in range(0, height, rows):
        end = min(start + rows, height)
        y, x = np.indices((end - start, width), dtype=np.float64)
        xy = pull(np.column_stack((x.ravel(), y.ravel() + start)))
        if not np.isfinite(xy).all():
            raise ValidationError("Piecewise affine map produced nonfinite coordinates")
        inside = ((xy >= -_PIXEL_TOLERANCE) & (xy <= last_center + _PIXEL_TOLERANCE)).all(axis=1)
        valid[start:end] = inside.reshape(end - start, width)
        batch = maps[:, start:end]
        batch[:, valid[start:end]] = np.clip(xy[inside], 0, last_center).T
    return maps[0], maps[1], valid


class PiecewiseAffineWarp(ImageTool):
    type_id, title, subtype = (
        "skimage.piecewise_affine",
        "Register image (piecewise affine)",
        "Registration",
    )
    description = "Warp a source image onto a target grid using corresponding control landmarks."
    inputs = (
        Port("image"),
        Port("target", required=False, required_when_connected=True),
        Port("source_points", "data", required=False, required_when_connected=True),
        Port("target_points", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("valid_mask", visual_type="mask"),
        Port("map_x"),
        Port("map_y"),
        Port("report", "data"),
    )
    defaults = {
        "source_points": [],
        "target_points": [],
        "width": 0,
        "height": 0,
        "interpolation": "linear",
        "border_value": 0.0,
        "minimum_valid_fraction": 0.0,
    }
    parameter_choices = {"interpolation": tuple(INTERPOLATION)}
    parameter_ranges = {
        "width": NumericRange(0, _MAX_AXIS, whole=True),
        "height": NumericRange(0, _MAX_AXIS, whole=True),
        "border_value": NumericRange(),
        "minimum_valid_fraction": NumericRange(0, 1),
    }
    parameter_help = {
        "source_points": "3–128 ordered [x,y] source pixel centers. Wired points take precedence.",
        "target_points": "Target pixel centers in the same order as the source.",
        "width": "Explicit target width. Zero uses the target frame width or source width.",
        "height": "Explicit target height. Zero uses the target frame height or source height.",
        "interpolation": "Pixel sampling. Float64 supports nearest, linear and Lanczos4.",
        "border_value": "Constant fill outside the fitted hull and for taps outside the source.",
        "minimum_valid_fraction": "Required fraction of target pixels with valid donor centers.",
    }
    input_help = {
        "target": "Optional reference image defining the output size and frame.",
        "source_points": "Ordered source [x,y] points on the source image grid.",
        "target_points": "Matching ordered target [x,y] points on the output grid.",
    }
    output_help = {
        "image": "Warped source pixels on the target grid, with source dtype, encoding and ticket.",
        "valid_mask": "255 at target pixels supported by the fitted mesh.",
        "map_x": "Float32 source X for each target pixel. Replay with constant border.",
        "map_y": "Float32 source Y for each target pixel. Pair with Map X from the same fit.",
        "report": "Control error, mesh size, destination coverage and sampling details.",
    }
    payload_reference = "image"
    flow_primary = ("image",)
    preview_safe = parallel_safe = process_inputs_readonly = True

    def process(self, inputs):
        p = self.parameters
        source = inputs["image"]
        source_size = list(source.shape[1::-1])
        source_context = self.input_payloads["image"]
        source_spatial = source_context["spatial"]
        target_context = self.input_payloads.get("target", {})
        target_point_context = self.input_payloads.get("target_points", {})
        target_spatial = target_context.get("spatial") or target_point_context.get("spatial")
        default_size = target_spatial["image_size"] if target_spatial else source_size
        output_size = [int(p["width"]) or default_size[0], int(p["height"]) or default_size[1]]
        if target_spatial and output_size != default_size:
            raise ValidationError("Output size must match the wired target grid", "width", "height")
        if any(
            min(size) < 2 or max(size) > _MAX_AXIS or math.prod(size) > _MAX_PIXELS
            for size in (source_size, output_size)
        ):
            raise ValidationError(
                "Use grids of at least 2×2, up to 2,097,152 pixels and 8192 per axis"
            )
        output_spatial = target_spatial or frame(output_size, f"{self.id}:piecewise-affine-target")
        check_spatial({"spatial": output_spatial}, output_size)
        for field, spatial in (
            ("source_points", source_spatial),
            ("target_points", output_spatial),
        ):
            require_same_frame(
                (
                    ValuePacket(None, {"spatial": spatial}),
                    ValuePacket(None, self.input_payloads.get(field, {})),
                ),
                message=f"{field} must be in the corresponding image grid",
            )
        source_points = _controls(
            inputs.get("source_points", p["source_points"]), source_size, "source_points"
        )
        target_points = _controls(
            inputs.get("target_points", p["target_points"]), output_size, "target_points"
        )
        if len(source_points) != len(target_points):
            raise ValidationError(
                "Provide one target point per source point", "source_points", "target_points"
            )

        image = image_value(source)
        interpolation = p["interpolation"]
        if image.dtype == np.float64 and interpolation == "cubic":
            raise ValidationError(
                "Use linear or float32 for cubic remap of float64 images", "interpolation"
            )
        fill = finite(p["border_value"], "Border value")
        limits = np.iinfo(image.dtype) if image.dtype.kind in "iu" else np.finfo(image.dtype)
        if not limits.min <= fill <= limits.max:
            raise ValidationError("Border value must fit the source sample range", "border_value")

        pull, control_error = _estimate(target_points, source_points)
        mx, my, valid = _sample_maps(pull, source_size, output_size)
        warped = cv2.remap(
            image,
            mx,
            my,
            INTERPOLATION[interpolation],
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(fill,) * 4,
        )
        if not np.isfinite(warped).all():
            raise ValidationError("Piecewise affine warp produced nonfinite samples")
        identity = {
            "source_spatial": source_spatial,
            "output_spatial": output_spatial,
            "source_points": source_points.tolist(),
            "target_points": target_points.tolist(),
        }
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        binding = {
            "model": "image_coordinate_map_v1",
            "id": signature,
            "source_size": source_size,
            "output_size": output_size,
            "source_spatial": source_spatial,
            "output_spatial": output_spatial,
        }
        context = {"spatial": output_spatial}
        image_context = {
            key: value
            for key, value in source_context.items()
            if key not in ("spatial", "pyramid", COORDINATE_MAP_TAG)
        }
        image_context.update(context)
        count = int(valid.sum())
        fraction = count / valid.size
        report = {
            "model": "image_piecewise_affine_v1",
            "direction": "output_to_input",
            "map_id": signature,
            **identity,
            "control_error": control_error,
            "triangle_count": len(pull.affines),
            "valid_pixels": count,
            "total_pixels": valid.size,
            "valid_fraction": fraction,
            "interpolation": interpolation,
            "border_value": fill,
            "invalid_donor_coordinate": _INVALID_DONOR,
        }
        passed = bool(count) and fraction >= float(p["minimum_valid_fraction"])
        drawings = {}
        if self.generate_graphics:
            marks = tuple(graphic_circle(x, y, 3, ACCEPTED) for x, y in target_points)
            drawings["Target controls"] = GraphicDrawing(marks, "image", from_output=True)
        return Result(
            {
                "image": ImageArray(warped, image_format(source)),
                "valid_mask": ImageArray(valid.astype(np.uint8) * 255, "gray"),
                "map_x": ImageArray(mx, "gray"),
                "map_y": ImageArray(my, "gray"),
                "report": report,
            },
            payloads={
                "image": image_context,
                "valid_mask": context,
                "map_x": {**context, COORDINATE_MAP_TAG: {**binding, "axis": "x"}},
                "map_y": {**context, COORDINATE_MAP_TAG: {**binding, "axis": "y"}},
                "report": context,
            },
            drawings=drawings,
            passed=passed,
            score=fraction,
            fail_reasons=(
                []
                if passed
                else [
                    {"code": "piecewise_affine.coverage", "message": "Too few valid target pixels"}
                ]
            ),
            message=f"{count}/{valid.size} valid pixels · {len(pull.affines)} triangles",
        )
