"""Author reusable annotations in the coordinate frame of an inspection image."""

import math
from pathlib import Path

import cv2
import numpy as np

from .core import Block, Port, Result
from .graphics_layers import (
    RESULT_GRAPHICS,
    GraphicDrawing,
    GraphicsBundle,
    graphic_circle,
    graphic_object,
)
from .parameter_validation import NumericRange, ValidationError
from .payloads import ValuePacket, require_same_frame
from .unicode_text import TextStyle, text_masks

COORDINATE = NumericRange(-500_000, 500_000)
COLOR_BYTE = NumericRange(0, 255, whole=True)
LINE_TYPES = {"connected_8": cv2.LINE_8, "connected_4": cv2.LINE_4, "antialiased": cv2.LINE_AA}
MARKER_TYPES = {
    "cross": cv2.MARKER_CROSS,
    "tilted_cross": cv2.MARKER_TILTED_CROSS,
    "star": cv2.MARKER_STAR,
    "diamond": cv2.MARKER_DIAMOND,
    "square": cv2.MARKER_SQUARE,
    "triangle_up": cv2.MARKER_TRIANGLE_UP,
    "triangle_down": cv2.MARKER_TRIANGLE_DOWN,
}
TWO_POINT_SHAPES = ("line", "arrow", "rectangle")
PATH_SHAPES = ("polyline", "polygon")
MAX_VERTICES = 4096


def annotation_point(value, field):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValidationError("Annotation point must be an [x, y] pair", field)
    if any(type(coordinate) not in (int, float) for coordinate in value):
        raise ValidationError("Annotation coordinates must be numbers", field)
    return tuple(
        COORDINATE.check(coordinate, "Annotation coordinate", field) for coordinate in value
    )


def annotation_text(value, field):
    if not isinstance(value, str) or not value.strip() or len(value) > 160:
        raise ValidationError("Annotation text must contain 1 to 160 characters", field)
    return value


def path_vertices(values, shape, field):
    minimum = 3 if shape == "polygon" else 2
    if not isinstance(values, (list, tuple)) or not minimum <= len(values) <= MAX_VERTICES:
        raise ValidationError(
            f"{shape.capitalize()} requires {minimum} to {MAX_VERTICES} vertices", field
        )
    return tuple(annotation_point(value, field) for value in values)


def ellipse_vertices(origin, p):
    """Sample in source coordinates so a mapped ellipse also follows perspective."""
    start = float(p["ellipse_start_degrees"])
    sweep = float(p["ellipse_sweep_degrees"])
    full = sweep == 360.0
    count = math.ceil(sweep / 2.0) + (0 if full else 1)
    phi = np.deg2rad(np.linspace(start, start + sweep, count, endpoint=not full))
    x = float(p["ellipse_radius_x"]) * np.cos(phi)
    y = float(p["ellipse_radius_y"]) * np.sin(phi)
    rotation = math.radians(float(p["ellipse_rotation_degrees"]))
    c, s = math.cos(rotation), math.sin(rotation)
    vertices = np.column_stack((origin[0] + c * x - s * y, origin[1] + s * x + c * y))
    if p["filled"] and not full:
        vertices = np.vstack((origin, vertices))
    return vertices, full or p["filled"]


class AnnotationLayer(Block):
    type_id, title, category = "cv.annotation_layer", "Add annotation layer", "Image processing"
    block_type, subtype = "Image processing", "Drawing"
    inputs = (
        Port("image"),
        Port("points", "data", required=False, required_when_connected=True),
        Port("text", "text", required=False, required_when_connected=True),
    )
    outputs = (Port(RESULT_GRAPHICS, "graphics", required=False),)
    defaults = {
        "shape": "rectangle",
        "layer_name": "annotation",
        "origin": [8.0, 8.0],
        "end": [64.0, 42.0],
        "vertices": [[8.0, 8.0], [64.0, 8.0], [64.0, 42.0]],
        "radius": 12.0,
        "ellipse_radius_x": 24.0,
        "ellipse_radius_y": 12.0,
        "ellipse_rotation_degrees": 0.0,
        "ellipse_start_degrees": 0.0,
        "ellipse_sweep_degrees": 360.0,
        "label": "Inspection",
        "color_rgb": [255, 197, 66],
        "thickness": 2,
        "filled": False,
        "line_type": "connected_8",
        "arrow_tip_fraction": 0.3,
        "marker_type": "cross",
        "marker_size": 12,
        "font_file": "",
        "font_size": 18,
        "font_index": 0,
        "text_direction": "auto",
        "text_outline": 1,
    }
    parameter_choices = {
        "shape": (
            "line", "rectangle", "circle", "label", "polyline", "polygon", "ellipse", "arrow",
            "marker",
        ),
        "line_type": tuple(LINE_TYPES),
        "marker_type": tuple(MARKER_TYPES),
        "text_direction": ("auto", "ltr", "rtl"),
    }
    parameter_ranges = {
        "font_size": NumericRange(8, 128, whole=True),
        "font_index": NumericRange(0, 255, whole=True),
        "text_outline": NumericRange(0, 8, whole=True),
        "radius": NumericRange(0.5, 100_000),
        "ellipse_radius_x": NumericRange(0.5, 100_000),
        "ellipse_radius_y": NumericRange(0.5, 100_000),
        "ellipse_rotation_degrees": NumericRange(-360, 360),
        "ellipse_start_degrees": NumericRange(0, 360),
        "ellipse_sweep_degrees": NumericRange(0.1, 360),
        "thickness": NumericRange(1, 32, whole=True),
        "arrow_tip_fraction": NumericRange(0, 1),
        "marker_size": NumericRange(1, 1024, whole=True),
    }
    parameter_help = {
        "origin": "Start, corner, center, or anchor in source pixels.",
        "end": "Second endpoint for lines and arrows, or opposite corner for a rectangle.",
        "vertices": "[x, y] pairs for polylines and polygons. Polygons close automatically.",
        "radius": "Circle radius in source pixels.",
        "ellipse_radius_x": "Ellipse semi-axis along its local X axis in source pixels.",
        "ellipse_radius_y": "Ellipse semi-axis along its local Y axis in source pixels.",
        "ellipse_rotation_degrees": "Clockwise rotation of the ellipse axes in source coordinates.",
        "ellipse_start_degrees": "Start angle in the ellipse's local axes, measured from +X.",
        "ellipse_sweep_degrees": "Clockwise arc length in degrees. 360 draws a complete ellipse.",
        "label": "Text displayed by the label shape. A wired text input takes precedence.",
        "color_rgb": "Three whole RGB values between 0 and 255.",
        "thickness": "Stroke width in rendered pixels for paths, outlines, arrows and markers.",
        "filled": "Fill rectangles, circles, polygons or ellipses. Partial ellipses fill a sector.",
        "line_type": "Rasterization mode for shapes. OpenCV antialiasing applies on 8-bit images.",
        "arrow_tip_fraction": "Tip length divided by rendered arrow length. Zero omits the tip.",
        "marker_type": "Symbol drawn at the mapped anchor.",
        "marker_size": "Marker size in rendered pixels.",
        "font_file": "Optional project-relative TTF/OTF/TTC font; empty uses bundled Noto Sans "
        "(Latin, Greek, Cyrillic). Select a font covering other scripts.",
        "font_size": "Label size in rendered pixels; frame transforms move its anchor only.",
        "font_index": "Face index in a font collection (TTC); normally zero.",
        "text_direction": "Auto uses available shaping. Explicit ltr/rtl requires Pillow Raqm; "
        "complex scripts also need a Raqm-capable build and a suitable font.",
        "text_outline": "Black outline width in rendered pixels; zero disables it.",
    }
    input_help = {
        "image": "Reference for the annotation's pixel frame and ticket.",
        "points": "Same-frame coordinates replacing geometry. Supply path vertices, two endpoints "
        "for a line, arrow or rectangle, or one center or anchor for the other shapes.",
        "text": "Optional label text from an upstream tool.",
    }
    process_inputs_readonly = True
    parallel_safe = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["font_file"], str) or len(p["font_file"]) > 4096:
            raise ValidationError("Font file must be a path string", "font_file")
        annotation_point(p["origin"], "origin")
        annotation_point(p["end"], "end")
        if p["shape"] in PATH_SHAPES:
            path_vertices(p["vertices"], p["shape"], "vertices")
        annotation_text(p["layer_name"], "layer_name")
        if p["shape"] == "label":
            annotation_text(p["label"], "label")
        color = p["color_rgb"]
        if not isinstance(color, (list, tuple)) or len(color) != 3:
            raise ValidationError("Color must be [red, green, blue]", "color_rgb")
        for value in color:
            COLOR_BYTE.check(value, "Color component", "color_rgb")
        if type(p["filled"]) is not bool:
            raise ValidationError("Filled must be true or false", "filled")

    def process(self, inputs):
        if not self.generate_graphics:
            # An annotation invocation completed even when its diagnostic layer is empty.
            return Result({RESULT_GRAPHICS: GraphicsBundle(())})
        p = self.parameters
        shape = p["shape"]
        origin, end = p["origin"], p["end"]
        vertices = p["vertices"]
        if "points" in inputs:
            context = self.input_payloads["points"]
            require_same_frame(
                (inputs["image"], ValuePacket(None, context)),
                message="Transform annotation points to the image frame first",
            )
            points = inputs["points"]
            if shape in PATH_SHAPES:
                vertices = points
            else:
                count = 2 if shape in TWO_POINT_SHAPES else 1
                if not isinstance(points, (list, tuple)) or len(points) != count:
                    raise ValidationError(f"{shape.capitalize()} needs {count} point(s)", "points")
                origin = annotation_point(points[0], "points")
                if count == 2:
                    end = annotation_point(points[1], "points")

        color = tuple(int(value) for value in reversed(p["color_rgb"]))
        thickness = int(p["thickness"])
        line_type = LINE_TYPES[p["line_type"]]
        options = {"thickness": thickness, "line_type": line_type}
        if shape == "circle":
            item = graphic_circle(
                *origin, float(p["radius"]), color, filled=p["filled"], **options,
            )
        elif shape in ("rectangle", "ellipse", *PATH_SHAPES):
            if shape == "rectangle":
                x, y = origin
                right, bottom = end
                vertices, closed = (origin, (right, y), end, (x, bottom)), True
            elif shape == "ellipse":
                vertices, closed = ellipse_vertices(origin, p)
            else:
                field = "points" if "points" in inputs else "vertices"
                vertices = path_vertices(vertices, shape, field)
                closed = shape == "polygon"
            kind = "filled_polygon" if closed and p["filled"] else "polyline"
            item = graphic_object(kind, vertices, color, closed=closed, **options)
        elif shape == "marker":
            item = graphic_object(
                "marker", (origin,), color, marker_type=MARKER_TYPES[p["marker_type"]],
                marker_size=int(p["marker_size"]), marker_thickness=thickness, line_type=line_type,
            )
        elif shape == "arrow":
            item = graphic_object(
                "arrow", (origin, end), color, tip_length=float(p["arrow_tip_fraction"]), **options,
            )
        elif shape == "label":
            label = annotation_text(inputs.get("text", p["label"]), "text")
            font_file = p["font_file"]
            if font_file:
                font_file = str(((self.project_dir or Path.cwd()) / font_file).resolve())
            style = TextStyle(
                font_file, int(p["font_size"]), int(p["font_index"]),
                p["text_direction"], int(p["text_outline"]),
            )
            try:
                text_masks(label, style)
            except (OSError, ValueError, UnicodeError) as exc:
                raise ValidationError(f"Cannot render annotation: {exc}", "font_file") from exc
            item = graphic_object("label", (origin,), color, text=label, text_style=style)
        else:
            item = graphic_object("polyline", (origin, end), color, **options)
        return Result(
            {},
            drawings={p["layer_name"]: GraphicDrawing((item,))},
            message=f"{shape.capitalize()} · {p['layer_name']}",
        )
