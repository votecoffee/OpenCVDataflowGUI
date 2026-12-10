"""Measure simplified contour bounds while preserving collection IDs and frames."""

import cv2
import numpy as np

from .collection_tools import _local_collection_payload, read_collection
from .core import Block, Port, Result
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_box, graphic_circle, graphic_object
from .objects import circle_item, contour_item
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame

MAX_SOURCE_VERTICES = 1_000_000


class ContourEnclosures(Block):
    type_id, title = "inspect.contour_enclosures", "Contour rectangles and enclosing circles"
    category, block_type, subtype = "Inspection", "Inspection", "Measurements"
    inputs = (Port("collection", "data"), Port("image", required=False, required_when_connected=True))
    outputs = (
        Port("polygons", "data"), Port("boxes", "data"), Port("circles", "data"),
        Port("count", "number"), Port("overlay", required=False),
    )
    defaults = {
        "epsilon_pixels": 3.0,
        "maximum_drawn": 100,
        "draw_polygons": True,
        "draw_boxes": True,
        "draw_circles": True,
    }
    parameter_ranges = {
        "epsilon_pixels": NumericRange(0, 1_000_000),
        "maximum_drawn": NumericRange(0, 500, whole=True),
    }
    parameter_help = {
        "epsilon_pixels": "Approximation tolerance. Zero measures the original contour vertices.",
        "maximum_drawn": "Maximum number of collection items shown. All items are measured.",
    }
    input_help = {
        "collection": "Contour collection from Find contours or a collection filter.",
        "image": "Optional aligned image for rendering the selected overlay layers.",
    }
    output_help = {
        "polygons": "Simplified contours with their original collection IDs.",
        "boxes": "Axis-aligned OpenCV bounding rectangles for the simplified contours.",
        "circles": "OpenCV minimum enclosing circles for the simplified contours.",
    }
    composes_result_image = True
    process_inputs_readonly = True
    parallel_safe = True

    def process(self, inputs):
        data, payload = read_collection(self, inputs)
        if data["kind"] != "contours":
            raise ValidationError("Connect a contour collection", "collection")
        image = inputs.get("image")
        if image is not None:
            if data["image_size"] != [image.shape[1], image.shape[0]]:
                raise ValidationError("Contour collection and overlay image dimensions differ", "image")
            try:
                require_same_frame(
                    (image, ValuePacket(None, _local_collection_payload(data, payload))),
                    message="Contour collection and overlay image use different coordinate frames",
                )
            except ValueError as exc:
                raise ValidationError(str(exc), "image") from exc

        p = self.parameters
        epsilon = float(p["epsilon_pixels"])
        total = 0
        polygons, boxes, circles = [], [], []
        for item in data["items"]:
            uid, geometry = item["id"], item["geometry"]
            points = np.asarray(geometry.get("points"), dtype=np.float32)
            if (
                points.ndim != 2 or points.shape[1] != 2 or len(points) == 0
                or not np.isfinite(points).all() or np.any(np.abs(points) > 1_000_000)
            ):
                raise ValidationError(f"Contour {uid} needs finite [x,y] vertices", "collection")
            total += len(points)
            if total > MAX_SOURCE_VERTICES:
                raise ValidationError("Contour collection exceeds one million vertices", "collection")
            if epsilon > 0:
                points = cv2.approxPolyDP(points, epsilon, True).reshape(-1, 2)
            polygon = contour_item(points, uid, geometry.get("hierarchy"))
            polygons.append(polygon)
            x, y, width, height = (
                int(polygon["metrics"][key]) for key in ("x", "y", "width", "height")
            )
            right, bottom = x + width - 1, y + height - 1
            bounds = np.float32([[x, y], [right, y], [right, bottom], [x, bottom]])
            boxes.append(contour_item(bounds, uid))
            (cx, cy), radius = cv2.minEnclosingCircle(points)
            circles.append(circle_item((cx, cy, radius), None, uid))

        outputs = {
            "polygons": {**data, "items": polygons},
            "boxes": {**data, "kind": "boxes", "items": boxes},
            "circles": {**data, "kind": "circles", "items": circles},
            "count": len(polygons),
            "overlay": NO_VALUE,
        }
        contexts = dict.fromkeys(("polygons", "boxes", "circles", "count"), payload)
        drawings = {}
        limit = int(float(p["maximum_drawn"]))
        if self.generate_graphics and limit and polygons:
            drawings = self.enclosure_drawings(polygons, boxes, circles, p, limit)
            if image is not None and drawings:
                overlay = overlay_image(image)
                x, y = data.get("origin", [0, 0])
                to_local = np.float64([[1, 0, -x], [0, 1, -y], [0, 0, 1]])
                for drawing in drawings.values():
                    for obj in drawing.objects:
                        draw_object(overlay, obj, to_local)
                outputs["overlay"] = overlay
                contexts["overlay"] = self.input_payloads["image"]
        return Result(
            outputs, payloads=contexts, drawings=drawings,
            message=f"{len(polygons)} contour enclosures",
        )

    @staticmethod
    def enclosure_drawings(polygons, boxes, circles, parameters, limit):
        layers = {}
        if parameters["draw_circles"]:
            layers["Enclosing circles"] = tuple(
                graphic_circle(*item["geometry"]["center"], item["geometry"]["radius"], (255, 170, 75))
                for item in circles[:limit]
            )
        if parameters["draw_boxes"]:
            layers["Bounding rectangles"] = tuple(
                graphic_box(*(item["metrics"][key] for key in ("x", "y", "width", "height")), (50, 210, 255))
                for item in boxes[:limit]
            )
        if parameters["draw_polygons"]:
            layers["Simplified contours"] = tuple(
                graphic_object("polyline", item["geometry"]["points"], (95, 240, 100), closed=True)
                for item in polygons[:limit]
            )
        return {name: GraphicDrawing(objects, "polygons", from_output=True) for name, objects in layers.items()}
