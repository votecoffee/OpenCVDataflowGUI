"""Bounded native Haar features with reusable, ROI-relative layouts."""

from bisect import bisect_right
from itertools import accumulate

import numpy as np

from .active_contours import _color_samples, _image_samples, _luminance
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_box
from .parameter_validation import NumericRange, ValidationError
from .payloads import ValuePacket, require_same_frame
from .skimage_corners import _feature_module

_FAMILIES = {
    "type-2-x": ((0, 0), (1, 0)),
    "type-2-y": ((0, 0), (0, 1)),
    "type-3-x": ((0, 0), (1, 0), (2, 0)),
    "type-3-y": ((0, 0), (0, 1), (0, 2)),
    "type-4": ((0, 0), (1, 0), (1, 1), (0, 1)),
}
_PER_FAMILY_LIMIT = 1024
_LAYOUT_MODEL = "haar_layout_v1"
_MAX_FEATURES = _PER_FAMILY_LIMIT * len(_FAMILIES)


def _rectangle(value):
    if not isinstance(value, list) or len(value) != 4:
        raise ValidationError("Enter [X, Y, width, height]", "rectangle")
    x, y, width, height = value
    if any(type(v) is not int for v in value) or min(x, y) < 0 or min(width, height) < 1:
        raise ValidationError(
            "Rectangle needs nonnegative coordinates and positive whole sizes", "rectangle"
        )
    return x, y, width, height


def _extent(block, source, region):
    height, width = source.shape[:2]
    if region is None:
        values = block.parameters["rectangle"] or [0, 0, width, height]
    else:
        if (
            not isinstance(region, dict)
            or region.get("model") != "image_region_v1"
            or region.get("shape") != "rectangle"
            or region.get("invert", False)
            or region.get("image_size") != [width, height]
        ):
            raise ValidationError("Haar features require a rectangle on the source image grid")
        payload = block.input_payloads["region"].copy()
        if region.get("coordinate_context"):
            payload["spatial"] = region["coordinate_context"]
        require_same_frame(
            (source, ValuePacket(region, payload)),
            message="Haar region must use the source coordinate frame",
        )
        values = region.get("rectangle")
    x, y, columns, rows = _rectangle(values)
    if x + columns > width or y + rows > height:
        raise ValidationError("Haar rectangle must be entirely inside the source image")
    return x, y, columns, rows


def _rectangles(family, x, y, dx, dy):
    return [
        [x + i * dx, y + j * dy, x + (i + 1) * dx - 1, y + (j + 1) * dy - 1]
        for i, j in _FAMILIES[family]
    ]


def _sample_family(width, height, family, limit):
    tiles = _FAMILIES[family]
    nx = 1 + max(i for i, _ in tiles)
    ny = 1 + max(j for _, j in tiles)
    x_counts = [(width - x) // nx for x in range(width)]
    y_counts = [(height - y) // ny for y in range(height)]
    x_prefix = [0, *accumulate(x_counts)]
    y_prefix = [0, *accumulate(count * x_prefix[-1] for count in y_counts)]
    total = y_prefix[-1]
    count = min(total, limit)
    features = []
    for index in range(count):
        # Rank is in native lexicographic (y, x, dy, dx) order within this family.
        rank = index * (total - 1) // max(count - 1, 1)
        y = bisect_right(y_prefix, rank) - 1
        rank -= y_prefix[y]
        x = bisect_right(x_prefix, rank // y_counts[y]) - 1
        dy, dx = divmod(rank - x_prefix[x] * y_counts[y], x_counts[x])
        features.append({"family": family, "rectangles": _rectangles(family, x, y, dx + 1, dy + 1)})
    return features


def _layout(width, height, family, limit):
    families = _FAMILIES if family == "all" else (family,)
    features = [item for name in families for item in _sample_family(width, height, name, limit)]
    return {"model": _LAYOUT_MODEL, "window_size": [width, height], "features": features}


def _native_coordinates(layout, width, height):
    if (
        not isinstance(layout, dict)
        or layout.get("model") != _LAYOUT_MODEL
        or layout.get("window_size") != [width, height]
    ):
        raise ValidationError("Haar layout must match the rectangle width and height")
    features = layout.get("features")
    if not isinstance(features, list) or not 1 <= len(features) <= _MAX_FEATURES:
        raise ValidationError(f"Haar layout needs 1–{_MAX_FEATURES} features")
    coordinates = np.empty(len(features), dtype=object)
    families = []
    for index, item in enumerate(features):
        if not isinstance(item, dict):
            raise ValidationError("Haar layout features must be objects")
        family, rects = item.get("family"), item.get("rectangles")
        if (
            not isinstance(family, str)
            or family not in _FAMILIES
            or not isinstance(rects, list)
            or len(rects) != len(_FAMILIES[family])
        ):
            raise ValidationError("Haar layout has an invalid family or rectangle count")
        for rect in rects:
            if (
                not isinstance(rect, list)
                or len(rect) != 4
                or any(type(v) is not int for v in rect)
                or not (0 <= rect[0] <= rect[2] < width and 0 <= rect[1] <= rect[3] < height)
            ):
                raise ValidationError("Haar layout has a rectangle outside its window")
        x0, y0, x1, y1 = rects[0]
        if rects != _rectangles(family, x0, y0, x1 - x0 + 1, y1 - y0 + 1):
            raise ValidationError("Haar layout rectangles must match their family's geometry")
        coordinates[index] = [[(y, x), (bottom, right)] for x, y, right, bottom in rects]
        families.append(family)
    return coordinates, np.asarray(families)


class HaarLikeFeature(Block):
    type_id, title = "skimage.haar_like_feature", "Haar-like descriptors"
    category = block_type = "Inspection"
    subtype = "Features"
    inputs = (
        Port("image"),
        Port("region", "data", visual_type="region", required=False, required_when_connected=True),
        Port("layout", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("descriptor", "data"),
        Port("layout", "data"),
        Port("value", "number"),
        Port("count", "number"),
    )
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = preview_safe = True
    defaults = {"rectangle": [], "family": "all", "features_per_family": 128, "feature_index": 0}
    parameter_choices = {"family": ("all", *_FAMILIES)}
    parameter_ranges = {
        "features_per_family": NumericRange(1, _PER_FAMILY_LIMIT, whole=True),
        "feature_index": NumericRange(0, _MAX_FEATURES - 1, whole=True),
    }
    parameter_help = {
        "rectangle": "Use [X, Y, width, height] or leave empty for the full image.",
        "family": "Choose one native feature family or all five when building the layout.",
        "features_per_family": "Sample up to this many entries in each family's native order.",
        "feature_index": "Zero-based descriptor column for the Value output and rectangle preview.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A) intensity image. Color is converted to luminance.",
        "region": "Optional rectangular input region on the image grid. Overrides Rectangle.",
        "layout": "Reuse an emitted layout at the same rectangle width and height.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["rectangle"] != []:
            _rectangle(p["rectangle"])

    def process(self, inputs):
        p, source = self.parameters, inputs["image"]
        samples = _color_samples(source, _image_samples(source))
        x, y, width, height = _extent(self, source, inputs.get("region"))
        layout = inputs.get("layout")
        if layout is None:
            layout = _layout(width, height, p["family"], int(p["features_per_family"]))
        coords, families = _native_coordinates(layout, width, height)
        index = int(p["feature_index"])
        if index >= len(coords):
            raise ValidationError(
                "Feature index must refer to a descriptor column", "feature_index"
            )

        feature = _feature_module()
        from skimage.transform import integral_image

        cropped = samples[y : y + height, x : x + width]
        gray = _luminance(source, cropped).astype(np.float64, copy=False)
        integral = integral_image(gray)
        descriptor = feature.haar_like_feature(
            integral,
            0,
            0,
            width,
            height,
            feature_type=families,
            feature_coord=coords,
        )
        drawings = {}
        if self.generate_graphics:
            rectangles = layout["features"][index]["rectangles"]
            drawings["Haar feature"] = GraphicDrawing(
                tuple(
                    graphic_box(
                        x + left,
                        y + top,
                        right - left + 1,
                        bottom - top + 1,
                        (45, 165, 250) if i % 2 else (245, 165, 45),
                    )
                    for i, (left, top, right, bottom) in enumerate(rectangles)
                )
            )
        return Result(
            {
                "descriptor": descriptor.tolist(),
                "layout": layout,
                "value": float(descriptor[index]),
                "count": len(coords),
            },
            drawings=drawings,
            message=f"{len(coords)} Haar features in source intensity units",
        )
