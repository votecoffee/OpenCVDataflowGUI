"""Dense native scikit-image DAISY descriptors and their source grid."""

from math import cos, pi, sin

import numpy as np

from .active_contours import _color_samples, _image_samples, _luminance
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_circle, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .result_graphics import ACCEPTED
from .selection import selection_mask
from .skimage_corners import _feature_module

_MAX_WORKSPACE_VALUES = 24_000_000
_MAX_GRID = 4096
_MAX_DESCRIPTOR_VALUES = 1_048_576


def _optional_sequence(values, field, limits):
    if not isinstance(values, list) or len(values) > 8:
        raise ValidationError("Enter up to eight ring values", field)
    return [limits.check(value, "Ring value", field) for value in values]


def _settings(p):
    radii = _optional_sequence(p["ring_radii"], "ring_radii", NumericRange(1, 128, whole=True))
    sigmas = _optional_sequence(p["ring_sigmas"], "ring_sigmas", NumericRange(0, 64))
    if any(first >= second for first, second in zip(radii, radii[1:])):
        raise ValidationError("Ring radii must increase from the center out", "ring_radii")
    if radii and sigmas and len(radii) != len(sigmas):
        raise ValidationError(
            "Provide one sigma per custom ring radius", "ring_sigmas", "ring_radii"
        )
    radius = radii[-1] if radii else int(p["radius"])
    rings = len(radii) or len(sigmas) or int(p["rings"])
    histograms, orientations = int(p["histograms"]), int(p["orientations"])
    width = (rings * histograms + 1) * orientations
    if width > 512:
        raise ValidationError(
            "Use up to 512 values per descriptor", "rings", "histograms", "orientations"
        )
    # scikit-image 0.26 takes len(sigmas) - 1 rings, duplicates the first
    # sigma for the center, and leaves the last supplied entry unused.
    native_options = {
        "radius": radius,
        "rings": rings,
        "histograms": histograms,
        "orientations": orientations,
        "normalization": p["normalization"],
        "sigmas": [*sigmas, sigmas[-1]] if sigmas else None,
        "ring_radii": radii or None,
    }
    layout = {
        "radius": radius,
        "histograms": histograms,
        "orientations": orientations,
        "normalization": p["normalization"],
        "ring_radii": radii or [radius * (i + 1) / rings for i in range(rings)],
        "ring_sigmas": sigmas or [radius * (i + 1) / (2 * rings) for i in range(rings)],
    }
    return native_options, layout, width


def _histogram_drawing(point, descriptor, settings):
    x, y = point
    orientations = settings["orientations"]
    n = settings["histograms"]
    samples = [(x, y, settings["ring_sigmas"][0])]
    for radius, sigma in zip(settings["ring_radii"], settings["ring_sigmas"], strict=True):
        samples.extend(
            (
                x + round(radius * cos(i * 2 * pi / n)),
                y + round(radius * sin(i * 2 * pi / n)),
                sigma,
            )
            for i in range(n)
        )
    peak = float(descriptor.max()) or 1.0
    color = (40, 180, 255)
    angles = [i * 2 * pi / orientations - pi for i in range(orientations)]
    objects = []
    for (cx, cy, sigma), bins in zip(samples, descriptor.reshape(-1, orientations), strict=True):
        arm = max(1.0, sigma)
        objects.append(graphic_circle(cx, cy, arm, color))
        for angle, strength in zip(angles, bins, strict=True):
            if strength > 0:
                length = float(strength) * arm / peak
                objects.append(
                    graphic_object(
                        "polyline",
                        [(cx, cy), (cx + length * cos(angle), cy + length * sin(angle))],
                        color,
                        thickness=1,
                    )
                )
    return GraphicDrawing(tuple(objects))


class DenseDaisy(Block):
    type_id, title, algorithm = "skimage.daisy", "Dense DAISY descriptors", "DAISY-skimage"
    category = block_type = "Inspection"
    subtype = "Features"
    inputs = (
        Port("image"),
        Port("mask", visual_type="mask", required=False, required_when_connected=True),
        Port("region", "data", visual_type="region", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("features", "data"),
        Port("points", "data"),
        Port("count", "number"),
    )
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    defaults = {
        "step": 12,
        "radius": 15,
        "rings": 3,
        "histograms": 8,
        "orientations": 8,
        "normalization": "l1",
        "ring_radii": [],
        "ring_sigmas": [],
        "show_histograms": False,
        "preview_index": 0,
    }
    parameter_choices = {"normalization": ("l1", "l2", "daisy", "off")}
    parameter_ranges = {
        "step": NumericRange(1, 8192, whole=True),
        "radius": NumericRange(1, 128, whole=True),
        "rings": NumericRange(1, 8, whole=True),
        "histograms": NumericRange(1, 32, whole=True),
        "orientations": NumericRange(2, 32, whole=True),
        "preview_index": NumericRange(0, _MAX_GRID - 1, whole=True),
    }
    parameter_help = {
        "step": "Spacing between grid centers in pixels, starting one radius inside the image.",
        "radius": "Outermost ring radius in pixels when Ring radii is empty.",
        "rings": "Number of rings when both custom lists are empty.",
        "histograms": "Number of histogram samples per ring.",
        "orientations": "Number of gradient direction bins per histogram.",
        "normalization": "Choose descriptor L1, descriptor L2, histogram L2, or raw values.",
        "ring_radii": "Optional increasing radii in pixels. Overrides Radius and Rings.",
        "ring_sigmas": "Optional Gaussian sigma per ring. The center shares the first sigma.",
        "preview_index": "Zero-based row of the selected descriptors for the histogram overlay.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A). Integer samples use scikit-image intensity scaling.",
        "mask": "Keep descriptor centers inside the mask. Neighborhoods use the full image.",
        "region": "Keep centers inside the region and any wired mask.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        _settings(self.parameters if parameters is None else parameters)

    def process(self, inputs):
        source = inputs["image"]
        options, settings, width = _settings(self.parameters)
        step, radius = int(self.parameters["step"]), settings["radius"]
        samples = _color_samples(source, _image_samples(source))
        image_height, image_width = samples.shape[:2]
        interior_height, interior_width = image_height - 2 * radius, image_width - 2 * radius
        if min(interior_height, interior_width) < 1:
            raise ValidationError("Both image axes must exceed twice the outer radius", "radius")
        grid_rows = (interior_height + step - 1) // step
        grid_columns = (interior_width + step - 1) // step
        count = grid_rows * grid_columns
        if count > _MAX_GRID or count * width > _MAX_DESCRIPTOR_VALUES:
            raise ValidationError(
                "DAISY output grid exceeds the descriptor limit. Increase Step.", "step"
            )
        scratch = (
            width * interior_height * interior_width
            + (options["rings"] + 2) * settings["orientations"] * image_height * image_width
        )
        if scratch > _MAX_WORKSPACE_VALUES:
            raise ValidationError(
                "DAISY workspace exceeds the limit. Crop or reduce histogram settings."
            )

        selection = selection_mask(inputs, source)
        feature = _feature_module()
        from skimage.util import img_as_float32

        gray = _luminance(source, img_as_float32(samples)).astype(np.float32, copy=False)
        dense = feature.daisy(gray, step=step, visualize=False, **options)
        if dense.shape != (grid_rows, grid_columns, width) or not np.isfinite(dense).all():
            raise ValidationError("Native DAISY returned an invalid descriptor grid")
        xs = np.arange(grid_columns) * step + radius
        ys = np.arange(grid_rows) * step + radius
        selected = (
            np.arange(count)
            if selection is None
            else np.flatnonzero(selection[np.ix_(ys, xs)].ravel())
        )
        grid_y, grid_x = np.divmod(selected, grid_columns)
        points = np.column_stack((xs[grid_x], ys[grid_y])).tolist()
        descriptors = dense[grid_y, grid_x]
        features = {
            "algorithm": self.algorithm,
            "descriptor_size": width,
            "descriptor_settings": settings,
            "image_size": [image_width, image_height],
            "grid": {"origin": [radius, radius], "step": step, "shape": [grid_rows, grid_columns]},
            "keypoints": [
                {
                    "point": point,
                    "size": 2 * radius,
                    "angle": -1.0,
                    "response": 0.0,
                    "octave": 0,
                    "source_index": index,
                }
                for point, index in zip(points, selected.tolist(), strict=True)
            ],
            "descriptors": descriptors.tolist(),
        }
        drawings = {}
        if self.generate_graphics and points:
            drawings["DAISY grid"] = GraphicDrawing(
                tuple(graphic_object("marker", [point], ACCEPTED, thickness=1) for point in points)
            )
            index = int(self.parameters["preview_index"])
            if self.parameters["show_histograms"] and index < len(points):
                drawings["DAISY histograms"] = _histogram_drawing(
                    points[index], descriptors[index], settings
                )
        return Result(
            {"image": source, "features": features, "points": points, "count": len(points)},
            drawings=drawings,
            message=f"{len(points)} DAISY descriptors on the source grid",
        )
