"""Signed pixel distances to a closed contour."""

import cv2
import numpy as np

from .contour_analysis import read_contour
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, draw_object, graphic_circle
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .selection import SELECTION_INPUTS, selection_mask

MAX_MAP_PIXELS = 1_048_576
MAX_SEGMENT_TESTS = 160_000_000


def signed_distance_preview(distances, minimum, maximum):
    display = np.zeros((*distances.shape, 3), np.uint8)
    outside = distances < 0
    inside = distances > 0
    if minimum < 0:
        display[outside, 0] = np.clip(255 - 255 * (distances[outside] / minimum), 0, 255)
    if maximum > 0:
        display[inside, 2] = np.clip(255 - 255 * (distances[inside] / maximum), 0, 255)
    display[distances == 0] = 255
    return display


class ContourDistanceMap(Block):
    """Measure signed distances at pixel centers against a single outline."""

    type_id, title = "inspect.contour_distance_map", "Signed contour distance map"
    category, block_type, subtype = "Inspection", "Inspection", "Measurements"
    inputs = (*SELECTION_INPUTS, Port("contour", "data"))
    outputs = (
        Port("preview", required=False), Port("distance"),
        Port("maximum", "number"), Port("measurements", "data"),
    )
    defaults = {"item_index": 0, "make_preview": True, "show_circle": True}
    parameter_ranges = {"item_index": NumericRange(0, whole=True)}
    parameter_help = {
        "item_index": "Zero-based contour collection item. A blob uses its largest boundary.",
        "make_preview": "Create a blue exterior, white boundary and red interior preview.",
        "show_circle": "Draw the circle centered at the deepest sampled interior pixel.",
    }
    input_help = {
        "image": "Image that defines the calculation grid. Its intensities are ignored.",
        "contour": "Ordered [x,y] points or a contour collection on the same grid as the image.",
        "mask": "Optional measurement mask. Distances are NaN outside the selected pixels.",
        "region": "Optional region of pixels to measure, intersected with the mask if both are wired.",
    }
    process_inputs_readonly = True
    parallel_safe = True

    def process(self, inputs):
        image = inputs["image"]
        height, width = image.shape[:2]
        if not 0 < width * height <= MAX_MAP_PIXELS:
            raise ValidationError("Distance map requires 1 to 1,048,576 pixels. Crop the image first.")
        p = self.parameters
        source = inputs["contour"]
        _, native, _, contour_payload = read_contour(self, inputs, "contour", p["item_index"])
        image_size = [width, height]
        contour_size = contour_payload.get("spatial", {}).get("image_size")
        if isinstance(source, dict):
            contour_size = source["image_size"]
        if contour_size is not None and contour_size != image_size:
            raise ValidationError("Contour and distance map image dimensions differ", "contour")
        try:
            require_same_frame(
                (image, ValuePacket(None, contour_payload)),
                message="Contour and distance map image use different coordinate frames",
            )
        except ValueError as exc:
            raise ValidationError(str(exc), "contour") from exc

        selection = selection_mask(inputs, image)
        count = width * height if selection is None else cv2.countNonZero(selection)
        if count == 0:
            raise ValidationError("Distance map selection contains no pixels")
        if count * len(native) > MAX_SEGMENT_TESTS:
            raise ValidationError("Distance map exceeds 160 million point–edge tests. "
                                  "Select a smaller region or simplify the contour.")
        test = cv2.pointPolygonTest
        if selection is None:
            values = (test(native, (x, y), True) for y in range(height) for x in range(width))
            distances = np.fromiter(values, np.float32, count).reshape(height, width)
        else:
            rows, columns = np.nonzero(selection)
            values = (
                test(native, (int(x), int(y)), True) for x, y in zip(columns, rows)
            )
            distances = np.full((height, width), np.nan, np.float32)
            distances[rows, columns] = np.fromiter(values, np.float32, count)
        minimum, maximum, _, center = cv2.minMaxLoc(distances, mask=selection)
        measurements = {
            "minimum": minimum,
            "maximum": maximum,
            "maximum_location": list(center),
            "selected_pixels": count,
            "contour_vertices": len(native),
            "inscribed_circle": {"center": list(center), "radius": maximum} if maximum > 0 else None,
        }

        preview = signed_distance_preview(distances, minimum, maximum) if p["make_preview"] else NO_VALUE
        drawings, graphics = {}, {}
        if self.generate_graphics and p["show_circle"] and maximum > 0:
            name = "Sampled inscribed circle"
            circle = graphic_circle(*center, maximum, (255, 255, 255))
            drawings[name] = GraphicDrawing((circle,))
            if preview is not NO_VALUE:
                rendered = preview.copy()
                draw_object(rendered, circle, np.eye(3))
                graphics[name] = rendered
        outputs = {"preview": preview, "distance": distances, "maximum": maximum,
                   "measurements": measurements}
        return Result(
            outputs,
            payloads={name: self.input_payloads["image"] for name in outputs if outputs[name] is not NO_VALUE},
            drawings=drawings,
            graphics=graphics,
            message=f"Maximum signed distance {maximum:.4g} px",
        )
