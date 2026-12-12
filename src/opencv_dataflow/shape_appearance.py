"""Compare contour shape and appearance on the source image grids."""

import cv2
import numpy as np

from .contour_analysis import read_ordered_points
from .core import Port, Result
from .graphics_layers import GraphicDrawing, graphic_object
from .images import format_image, opencv_image
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .processing import image_value
from .result_graphics import ACCEPTED, REJECTED
from .shape_context import (
    ALIGNMENTS,
    ShapeContextDistance,
    make_shape_context,
    sample_closed_contour,
)
from .tickets import ticket_key

METRICS = ("normalized squared error", "OpenCV byte cost")
MAX_CANVAS_PIXELS = 1_048_576
MAX_WORK = 24_000_000


def matching_points(block, inputs, role):
    image_port = f"{role}_image"
    source = inputs[image_port]
    width, height = source.shape[1], source.shape[0]
    if min(width, height) < 2:
        raise ValidationError("Appearance needs images at least 2 × 2", image_port)
    points, point_context = read_ordered_points(
        block, inputs, role, block.parameters[f"{role}_index"]
    )
    image_context = block.input_payloads[image_port]
    require_same_frame(
        (ValuePacket(None, point_context), ValuePacket(None, image_context)),
        message=f"{role.title()} contour belongs to a different image frame",
    )
    for context in (image_context, point_context):
        spatial = context.get("spatial")
        if spatial and spatial["image_size"] != [width, height]:
            raise ValidationError(
                f"{role.title()} frame size differs from its image", role, image_port
            )
    first, second = point_context.get("ticket"), image_context.get("ticket")
    if first is not None and second is not None and ticket_key(first) != ticket_key(second):
        raise ValidationError(
            f"{role.title()} contour and image belong to different tickets", role, image_port
        )
    if np.any(points < 0) or np.any(points > np.array([width - 1, height - 1])):
        raise ValidationError(
            f"{role.title()} contour points must lie inside its image", role, image_port
        )
    return sample_closed_contour(
        points,
        int(block.parameters["samples"]),
        preserve_coordinates=True,
    )


def gray_unit(source, port):
    values = image_value(source, (np.uint8, np.uint16, np.float32, np.float64))
    if values.dtype.kind == "f" and (values.min() < 0 or values.max() > 1):
        raise ValidationError("Appearance expects floating intensity values in [0, 1]", port)
    return format_image(opencv_image(source), "gray", "float32")


def normalized_appearance(transformer, reference, sample, points, canvas_size, sigma):
    """Pull a unit intensity plane and its support through the fitted warp."""
    height, width = canvas_size
    moving = np.zeros((height, width, 2), np.float32)
    moving[: sample.shape[0], : sample.shape[1], 0] = sample
    moving[: sample.shape[0], : sample.shape[1], 1] = 1.0
    warped = transformer.warpImage(
        moving,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    if warped is None or warped.shape != moving.shape or not np.isfinite(warped).all():
        raise ValidationError("OpenCV returned an invalid appearance warp")
    local = warped[: reference.shape[0], : reference.shape[1]]
    support = (local[..., 1] >= 1.0 - 1e-6).astype(np.float32)
    squared = (local[..., 0] - reference) ** 2 * support
    weights = []
    for plane in (squared, support):
        neighborhood = cv2.GaussianBlur(plane, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
        weighted = cv2.remap(
            neighborhood,
            points[..., 0],
            points[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        weights.append(float(weighted.mean(dtype=np.float64)))
    error, coverage = weights
    return error / coverage if coverage > 1e-9 else NO_VALUE, min(1.0, coverage)


class ContourAppearanceDistance(ShapeContextDistance):
    type_id, title = "inspect.shape_context_appearance", "Compare contours and appearance"
    description = "Align two contours and combine shape distance with nearby image differences."
    inputs = (
        *ShapeContextDistance.inputs,
        Port("reference_image"),
        Port("sample_image"),
    )
    outputs = (
        Port("image"),
        Port("distance", "number", required=False),
        Port("geometry_distance", "number"),
        Port("appearance_distance", "number", required=False),
        Port("report", "data"),
    )
    defaults = {
        **ShapeContextDistance.defaults,
        "iterations": 1,
        "appearance_metric": METRICS[0],
        "appearance_weight": 1.0,
        "appearance_sigma": 8.0,
        "minimum_coverage": 0.75,
    }
    parameter_choices = {
        **ShapeContextDistance.parameter_choices,
        "appearance_metric": METRICS,
    }
    parameter_ranges = {
        **ShapeContextDistance.parameter_ranges,
        "appearance_weight": NumericRange(0, 100),
        "appearance_sigma": NumericRange(0.5, 48),
        "minimum_coverage": NumericRange(0, 1),
    }
    parameter_help = {
        **ShapeContextDistance.parameter_help,
        "iterations": "Appearance uses one alignment round.",
        "appearance_metric": "Use symmetric squared intensity error or OpenCV's native 8-bit cost.",
        "appearance_weight": "Combine the appearance cost with weighted shape and bending terms.",
        "appearance_sigma": "Gaussian neighborhood width in comparison-image pixels.",
        "minimum_coverage": "Minimum shared Gaussian support for normalized squared error.",
    }
    input_help = {
        **ShapeContextDistance.input_help,
        "reference_image": "Image corresponding to the reference contour's pixel grid.",
        "sample_image": "Image corresponding to the sample contour's pixel grid.",
    }
    output_help = {
        "image": "Original sample image with optional contour and distance graphics.",
        "distance": "Combined distance. Smaller values indicate closer matches.",
        "geometry_distance": "Native weighted shape context and bending terms.",
        "appearance_distance": "Unweighted appearance cost, when available.",
        "report": "Metric, alignment, source sizes, weights, and available image coverage.",
    }
    payload_reference = "sample_image"

    def has_distance_weight(self, p):
        return float(p["appearance_weight"]) > 0 or super().has_distance_weight(p)

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if float(p["appearance_weight"]) > 0 and p["iterations"] != 1:
            raise ValidationError("Appearance scoring requires one alignment round", "iterations")

    def process(self, inputs):
        p = self.parameters
        appearance_weight = float(p["appearance_weight"])
        reference, sample = (inputs[f"{role}_image"] for role in ("reference", "sample"))
        canvas = tuple(
            max(a, b) for a, b in zip(reference.shape[:2], sample.shape[:2], strict=True)
        )
        area = canvas[0] * canvas[1]
        if (
            max(canvas) >= 32767
            or area > MAX_CANVAS_PIXELS
            or (appearance_weight and area * p["samples"] > MAX_WORK)
        ):
            raise ValidationError(
                "Appearance work limit exceeded. Crop the images or reduce contour samples.",
                "reference_image",
                "sample_image",
                "samples",
            )
        points = [matching_points(self, inputs, role) for role in ("reference", "sample")]
        extractor, transformer = make_shape_context(p)
        geometry = extractor.computeDistance(*points)
        if not np.isfinite(geometry):
            raise ValidationError("OpenCV returned a nonfinite shape-context distance")
        appearance, coverage = NO_VALUE, None
        distance = geometry
        if appearance_weight:
            images = [gray_unit(inputs[port], port) for port in ("reference_image", "sample_image")]
            appearance, coverage = self.compare_appearance(
                extractor, transformer, points, images, canvas
            )
            distance = (
                geometry + appearance_weight * appearance
                if appearance is not NO_VALUE
                else NO_VALUE
            )
        return self.finish(sample, points[1], geometry, appearance, distance, coverage)

    def compare_appearance(self, extractor, transformer, points, images, canvas):
        p = self.parameters
        if p["appearance_metric"] == METRICS[1]:
            if images[0].shape != images[1].shape:
                raise ValidationError(
                    "OpenCV byte cost needs both image grids to have the same size"
                )
            encoded = [np.rint(image * 255).astype(np.uint8) for image in images]
            extractor.setImages(*encoded)
            extractor.setStdDev(float(p["appearance_sigma"]))
            extractor.setShapeContextWeight(0.0)
            extractor.setBendingEnergyWeight(0.0)
            extractor.setImageAppearanceWeight(1.0)
            appearance = extractor.computeDistance(*points)
            if not np.isfinite(appearance) or appearance < 0:
                raise ValidationError("OpenCV returned an invalid image appearance cost")
            return appearance, None

        # TPS pulls sample pixels onto the reference grid. Affine warps forward instead.
        if p["alignment"] == ALIGNMENTS[0]:
            fixed, moving = images
            anchors = points[0]
        else:
            moving, fixed = images
            _, anchors = transformer.applyTransformation(points[0])
            if (
                anchors is None
                or anchors.shape != points[0].shape
                or not np.isfinite(anchors).all()
            ):
                raise ValidationError("OpenCV returned invalid affine appearance anchors")
        return normalized_appearance(
            transformer,
            fixed,
            moving,
            anchors,
            canvas,
            float(p["appearance_sigma"]),
        )

    def finish(self, sample, points, geometry, appearance, distance, coverage):
        p = self.parameters
        reasons = []
        if coverage is not None and (
            appearance is NO_VALUE or coverage < float(p["minimum_coverage"])
        ):
            reasons.append(
                {
                    "code": "shape_appearance.insufficient_support",
                    "message": f"Shared appearance support is {coverage:.1%}",
                }
            )
        limit = float(p["maximum_distance"])
        if p["check_distance"] and distance is not NO_VALUE and distance > limit:
            reasons.append(
                {
                    "code": "contour_distance_out_of_tolerance",
                    "message": f"Distance {distance:.6g} exceeds {limit:.6g}",
                }
            )
        drawings = {}
        message = (
            f"Combined distance {distance:.6g}"
            if distance is not NO_VALUE
            else "No appearance overlap"
        )
        if self.generate_graphics:
            color = REJECTED if reasons else ACCEPTED
            drawings["Sample contour"] = GraphicDrawing(
                (graphic_object("polyline", points[0], color, closed=True),),
                source="sample_image",
            )
        return Result(
            {
                "image": sample,
                "distance": distance,
                "geometry_distance": geometry,
                "appearance_distance": appearance,
                "report": {
                    "appearance_metric": p["appearance_metric"],
                    "alignment": p["alignment"],
                    "appearance_sigma": p["appearance_sigma"],
                    "shape_weight": p["shape_weight"],
                    "bending_weight": p["bending_weight"]
                    if p["alignment"] == ALIGNMENTS[0]
                    else 0.0,
                    "appearance_weight": p["appearance_weight"],
                    "coverage": coverage,
                },
            },
            drawings=drawings,
            passed=not reasons,
            message=message,
            fail_reasons=reasons,
        )
