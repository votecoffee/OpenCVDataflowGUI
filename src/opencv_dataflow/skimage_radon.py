"""Scikit-image forward Radon projections with an explicit sinogram frame."""

import math

import numpy as np

from .parameter_validation import ValidationError
from .payloads import frame
from .radon_projection import MAX_ROTATED_PIXELS, MAX_SIDE, RadonProjection, projection_intensity
from .remap_maps import _signature
from .selection import selection_mask
from .skimage_regions import INSTALL

_MAX_ANGLES = 1440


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
        if (
            not isinstance(values, list)
            or not 1 <= len(values) <= _MAX_ANGLES
            or any(type(angle) not in (int, float) or not -360 <= angle <= 360 for angle in values)
        ):
            raise ValidationError(
                "Use 1 to 1,440 angles in degrees within [-360, 360], or an empty list for a sweep",
                "angle_degrees",
            )
        return np.asarray(values, dtype=np.float64)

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
            source_spatial=self.input_payloads["image"]["spatial"],
            preserve_range=p["preserve_range"],
        )
        root = f"skimage-radon:{_signature(axes)}"
        spatial = frame([raw.shape[1], raw.shape[0]], root)
        for name in ("projection", "preview", "axes"):
            result.payloads[name] = {"spatial": spatial, "radon_axes": axes}
        return result
