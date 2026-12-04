"""Scikit-image Radon projections and filtered back projection."""

import math
from copy import deepcopy

import cv2
import numpy as np

from .core import Block, Port, Result
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import check_spatial, frame, moved_payload
from .processing import image_value
from .radon_projection import MAX_ROTATED_PIXELS, MAX_SIDE, RadonProjection, projection_intensity
from .remap_maps import _signature
from .selection import selection_mask
from .skimage_regions import INSTALL

_MAX_ANGLES = 1440
_MAX_FFT_CELLS = 4_194_304
_FILTERS = ("ramp", "shepp-logan", "cosine", "hamming", "hann", "none")


def _angle_array(values):
    if (
        not isinstance(values, list)
        or not 1 <= len(values) <= _MAX_ANGLES
        or any(type(angle) not in (int, float) or not -360 <= angle <= 360 for angle in values)
    ):
        raise ValidationError(
            "Use 1 to 1,440 angles in degrees within [-360, 360]", "angle_degrees"
        )
    return np.asarray(values, dtype=np.float64)


def _circular_input(pixels, selected, side):
    height, width = pixels.shape
    # Match the native square crop, then zero about its actual rotation center.
    left, top = (width - side + 1) // 2, (height - side + 1) // 2
    crop = np.s_[top : top + side, left : left + side]
    radius = side // 2
    yy, xx = np.ogrid[:side, :side]
    inside = (xx - radius) ** 2 + (yy - radius) ** 2 <= radius**2
    if selected is not None:
        inside &= selected[crop] != 0
    domain = np.zeros(pixels.shape, dtype=np.uint8)
    domain[crop] = inside.astype(np.uint8) * 255
    return np.where(inside, pixels[crop], 0), (left + radius, top + radius), domain


class SkimageRadonProjection(RadonProjection):
    type_id, title = "skimage.radon", "Radon projection (scikit-image)"
    description = "Build a sinogram with explicit angle and detector-bin coordinates."
    parallel_safe = preview_safe = process_inputs_readonly = True
    defaults = {
        **RadonProjection.defaults,
        "angle_degrees": [],
        "preserve_range": True,
    }
    parameter_help = {
        **RadonProjection.parameter_help,
        "angle_degrees": "Optional ordered list of angles in degrees. Empty uses the sweep.",
        "end_angle": "Sweep boundary. The span divided by the step is rounded to get the count.",
        "circle_crop": "Use the native centered square and zero outside its inscribed circle.",
        "preserve_range": "Keep intensity units. Off scales integer inputs to native float units.",
    }
    output_help = {
        **RadonProjection.output_help,
        "projection": "Sinogram with angle columns and signed detector-distance rows.",
        "axes": "Angle samples, detector spacing, and rotation center on the original pixel grid.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.preview_output = "preview"

    def angles(self, parameters):
        values = parameters["angle_degrees"]
        if isinstance(values, list) and not values:
            return super().angles(parameters)
        return _angle_array(values)

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["preserve_range"]) is not bool:
            raise ValidationError("Preserve range must be on or off", "preserve_range")

    def process(self, inputs):
        source = inputs["image"]
        height, width = source.shape[:2]
        if min(width, height) < 1 or max(width, height) > MAX_SIDE:
            raise ValidationError("Radon projection requires 1 to 4,096 pixels per source axis")
        p = self.parameters
        angles = self.angles(p)
        circle = p["circle_crop"]
        side = min(width, height) if circle else math.ceil(math.sqrt(2) * max(width, height))
        if side > MAX_SIDE or side * side * len(angles) > MAX_ROTATED_PIXELS:
            raise ValidationError("Radon exceeds the rotation budget. Crop or use fewer angles.")
        pixels = projection_intensity(source)
        domain = selection_mask(inputs, source)
        if circle:
            work, origin, domain = _circular_input(pixels, domain, side)
        else:
            work = pixels if domain is None else np.where(domain != 0, pixels, 0)
            origin = (width // 2, height // 2)
        try:
            from skimage.transform import radon
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        raw = radon(work, theta=angles, circle=circle, preserve_range=p["preserve_range"])
        if raw.shape != (side, len(angles)) or not np.isfinite(raw).all():
            raise ValidationError("Native Radon projection returned a nonfinite or unexpected grid")

        result = self.result_for(source, raw, origin, angles, domain)
        axes = result.outputs["axes"]
        axes.update(
            backend="skimage",
            preserve_range=p["preserve_range"],
        )
        root = f"skimage-radon:{_signature(axes)}"
        spatial = frame([raw.shape[1], raw.shape[0]], root)
        for name in ("projection", "preview", "axes"):
            result.payloads.setdefault(name, {}).update(
                spatial=spatial, radon_axes=axes, radon_grid=deepcopy(spatial)
            )
        return result


def _sinogram_axes(inputs, payload, size, requested):
    rows, columns = size
    if payload.get("radon_samples") == "preview":
        raise ValidationError("Connect the raw Projection output instead of the Radon preview")
    grid = payload.get("radon_grid")
    if grid is not None and grid != payload.get("spatial"):
        raise ValidationError("Sinogram detector and angle axes no longer match the original grid")
    attached = payload.get("radon_axes")
    axes = inputs.get("axes", attached)
    if attached is not None and attached != axes:
        raise ValidationError("Wired axes differ from the sinogram's attached axes")
    if "axes" in inputs and axes is None:
        raise ValidationError("Connect a Radon axes record")
    explicit = None if isinstance(requested, list) and not requested else _angle_array(requested)
    if axes is None:
        angles = np.linspace(0, 180, columns, endpoint=False) if explicit is None else explicit
    else:
        if (
            not isinstance(axes, dict)
            or axes.get("model") != "radon_axes_v1"
            or axes.get("distance_count") != rows
            or axes.get("distance_start_pixels") != -(rows // 2)
            or axes.get("distance_step_pixels") != 1
            or type(axes.get("circle_crop")) is not bool
        ):
            raise ValidationError("Expected a centered, unit-spaced Radon detector axis")
        angles = _angle_array(axes.get("angle_degrees"))
        if explicit is not None and not np.array_equal(angles, explicit):
            raise ValidationError(
                "Configured angles differ from the sinogram axes", "angle_degrees"
            )
    if len(angles) != columns:
        raise ValidationError("Provide one angle per sinogram column", "angle_degrees")
    return axes, angles


def _source_geometry(axes):
    if axes is None:
        return None, None, None
    size = axes.get("source_size")
    origin = axes.get("origin")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(n) is not int or not 1 <= n <= MAX_SIDE for n in size)
        or not isinstance(origin, list)
        or len(origin) != 2
        or any(
            type(value) is not int or not 0 <= value < length
            for value, length in zip(origin, size, strict=True)
        )
    ):
        raise ValidationError("Radon axes need a source size and an in-grid rotation center")
    spatial = axes.get("source_spatial")
    if spatial is None:
        spatial = frame(size)
    check_spatial({"spatial": spatial}, size)
    return size, origin, spatial


def _read_sinogram(source):
    sinogram = image_value(
        source,
        (np.uint8, np.uint16, np.int16, np.int32, np.float32, np.float64),
        require_finite=False,
    )
    if (
        sinogram.ndim != 2
        or image_format(source) != "gray"
        or not 2 <= sinogram.shape[0] <= MAX_SIDE
        or not 1 <= sinogram.shape[1] <= _MAX_ANGLES
    ):
        raise ValidationError("Use a scalar sinogram with 2–4,096 detectors and 1–1,440 angles")
    return sinogram


def _reconstruction_grid(block_id, side, origin, spatial):
    if spatial is None:
        return {"spatial": frame([side, side], f"{block_id}:reconstruction")}, None
    offset = [origin[0] - side // 2, origin[1] - side // 2]
    placement = np.eye(3)
    placement[:2, 2] = offset
    return moved_payload({"spatial": spatial}, placement, [side, side]), offset


def _reconstruction_support(side, circle):
    mask = np.full((side, side), 255, np.uint8)
    if circle:
        center = side // 2
        y, x = np.ogrid[:side, :side]
        mask[(x - center) ** 2 + (y - center) ** 2 > center**2] = 0
    return mask


def _reconstruction_preview(image):
    return {"Reconstruction": cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)}


class FilteredBackProjection(Block):
    type_id, title = "skimage.iradon", "Filtered back projection"
    category = block_type = "Inspection"
    subtype = "Measurements"
    description = "Reconstruct a floating-point image from a centered, angle-sampled sinogram."
    inputs = (
        Port("sinogram"),
        Port("axes", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("image"), Port("support_mask", visual_type="mask"), Port("info", "data"))
    defaults = {
        "angle_degrees": [],
        "filter": "ramp",
        "interpolation": "linear",
        "support": "auto",
        "output_size": 0,
        "preserve_range": True,
    }
    parameter_choices = {
        "filter": _FILTERS,
        "interpolation": ("linear", "nearest", "cubic"),
        "support": ("auto", "circle", "full"),
    }
    parameter_ranges = {"output_size": NumericRange(0, MAX_SIDE, whole=True)}
    parameter_help = {
        "angle_degrees": "One angle per column. Empty uses the axes or a regular half-turn.",
        "filter": "Frequency-domain filter. None uses unfiltered back projection.",
        "interpolation": "Sampling method along each detector profile.",
        "support": "Auto follows the sinogram axes. Untagged input defaults to circular support.",
        "output_size": "Side of the square image. Zero follows the detector or source geometry.",
        "preserve_range": "Keep raw units. Off applies native integer-to-float scaling.",
    }
    input_help = {
        "sinogram": "Raw projection values, one detector row per pixel and one angle per column.",
        "axes": "Optional Radon axis record for an imported raw sinogram.",
    }
    output_help = {
        "image": "Signed floating reconstruction with the recovered source coordinate frame.",
        "support_mask": "Geometric reconstruction domain, with zero outside circular support.",
        "info": "Used angles, filter, support, and reconstruction placement on the source grid.",
    }
    payload_reference = "sinogram"
    flow_primary = ("image",)
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        values = p["angle_degrees"]
        if not isinstance(values, list) or values:
            _angle_array(values)
        if type(p["preserve_range"]) is not bool:
            raise ValidationError("Preserve range must be on or off", "preserve_range")

    def process(self, inputs):
        p = self.parameters
        sinogram = _read_sinogram(inputs["sinogram"])
        rows, columns = sinogram.shape
        axes, angles = _sinogram_axes(
            inputs, self.input_payloads["sinogram"], sinogram.shape, p["angle_degrees"]
        )
        source_size, origin, spatial = _source_geometry(axes)
        circle = p["support"] == "circle" or (
            p["support"] == "auto" and (axes is None or axes["circle_crop"])
        )
        if circle:
            default_size = rows
        elif source_size is not None:
            default_size = max(source_size)
        else:
            default_size = math.isqrt(rows * rows // 2)
        side = int(p["output_size"]) or default_size
        working_rows = math.ceil(math.sqrt(2) * rows) if circle else rows
        fft_rows = max(64, 1 << (2 * working_rows - 1).bit_length())
        if fft_rows * columns > _MAX_FFT_CELLS or side * side * columns > MAX_ROTATED_PIXELS:
            raise ValidationError(
                "Back projection exceeds the work limit. Use fewer angles or pixels."
            )
        if p["interpolation"] == "cubic" and working_rows < 4:
            raise ValidationError("Cubic reconstruction requires at least four working detectors")
        if not np.isfinite(sinogram).all():
            raise ValidationError("Sinogram samples must be finite")
        try:
            from skimage.transform import iradon
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        output = iradon(
            sinogram,
            theta=angles,
            output_size=side,
            filter_name=None if p["filter"] == "none" else p["filter"],
            interpolation=p["interpolation"],
            circle=circle,
            preserve_range=p["preserve_range"],
        )
        if not np.isfinite(output).all():
            raise ValidationError("Back projection returned nonfinite values")
        support = _reconstruction_support(side, circle)
        context, offset = _reconstruction_grid(self.id, side, origin, spatial)
        outputs = {
            "image": ImageArray(output, "gray"),
            "support_mask": ImageArray(support, "gray"),
            "info": {
                "angle_degrees": angles.tolist(),
                "filter": p["filter"],
                "interpolation": p["interpolation"],
                "circle": circle,
                "output_size": side,
                "source_offset": offset,
            },
        }
        return Result(
            outputs,
            payloads={name: context for name in outputs},
            graphics=_reconstruction_preview(output) if self.capture_graphics else {},
            message=f"{side} × {side} reconstruction from {columns} projections",
        )
