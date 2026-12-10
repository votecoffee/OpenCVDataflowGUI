"""Principal-axis measurements of contour boundary samples."""

import math

import cv2
import numpy as np

from .collection_tools import _local_collection_payload, read_collection
from .core import Block, Port, Result
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame

MAX_SOURCE_VERTICES = 1_000_000


class ContourPCAOrientation(Block):
    type_id, title = "inspect.contour_pca_orientation", "Contour PCA orientation"
    category, block_type, subtype = "Inspection", "Inspection", "Measurements"
    inputs = (Port("collection", "data"), Port("image", required=False, required_when_connected=True))
    outputs = (
        Port("collection", "data"), Port("oriented", "data"),
        Port("count", "number"), Port("oriented_count", "number"), Port("overlay", required=False),
    )
    defaults = {
        "minimum_area": 100.0, "maximum_area": 100_000.0,
        "minimum_anisotropy": 0.10, "axis_scale": 2.0, "maximum_drawn": 100,
    }
    parameter_ranges = {
        "minimum_area": NumericRange(0), "maximum_area": NumericRange(0),
        "minimum_anisotropy": NumericRange(0, 1),
        "axis_scale": NumericRange(0.1, 20), "maximum_drawn": NumericRange(0, 500, whole=True),
    }
    parameter_help = {
        "minimum_area": "Inclusive minimum contour area in square pixels.",
        "maximum_area": "Inclusive maximum contour area in square pixels.",
        "minimum_anisotropy": "Minimum (λ₁ − λ₂) / (λ₁ + λ₂) to return a stable axis.",
        "axis_scale": "Draw each half-axis this many standard deviations from the sample mean.",
        "maximum_drawn": "Cap the number of displayed contours while keeping all measurements.",
    }
    input_help = {
        "collection": "Contour collection. Use uncompressed contours to sample every boundary pixel.",
        "image": "Optional image that shares the collection's pixel grid for the overlay.",
    }
    output_help = {
        "collection": "Area-filtered contours with PCA center and eigenpairs. Ambiguous angles are null.",
        "oriented": "Contours with stable axes, ready for a feature-relative pose.",
    }
    process_inputs_readonly = parallel_safe = True
    composes_result_image = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if float(p["minimum_area"]) > float(p["maximum_area"]):
            raise ValidationError("Minimum area must not exceed maximum area", "minimum_area", "maximum_area")

    def process(self, inputs):
        collection, context = read_collection(self, inputs)
        if collection["kind"] != "contours":
            raise ValidationError("Connect a contour collection", "collection")
        image = inputs.get("image")
        if image is not None:
            if collection["image_size"] != [image.shape[1], image.shape[0]]:
                raise ValidationError("Contour collection and overlay image dimensions differ", "image")
            try:
                require_same_frame(
                    (image, ValuePacket(None, _local_collection_payload(collection, context))),
                    message="Contour collection and overlay image use different coordinate frames",
                )
            except ValueError as exc:
                raise ValidationError(str(exc), "image") from exc

        p = self.parameters
        minimum_area, maximum_area = float(p["minimum_area"]), float(p["maximum_area"])
        minimum_anisotropy = float(p["minimum_anisotropy"])
        axis_scale = float(p["axis_scale"])
        draw_limit = int(float(p["maximum_drawn"])) if self.generate_graphics else 0
        measured, oriented = [], []
        objects = {"Boundary samples": [], "Principal axes": []}
        total = 0
        for item in collection["items"]:
            points = np.asarray(item["geometry"].get("points"), np.float64)
            if (
                points.ndim != 2 or points.shape[1] != 2 or len(points) < 1
                or not np.isfinite(points).all() or np.any(np.abs(points) > 1_000_000)
            ):
                raise ValidationError(f"Contour {item['id']} needs finite [x,y] vertices", "collection")
            total += len(points)
            if total > MAX_SOURCE_VERTICES:
                raise ValidationError("Contour collection exceeds one million vertices", "collection")
            area = cv2.contourArea(points.astype(np.float32))
            if len(points) < 2 or not minimum_area <= area <= maximum_area:
                continue
            mean, vectors, variances = cv2.PCACompute2(points, None)
            center = mean.ravel()
            variances = np.maximum(variances.ravel(), 0)
            major, minor = (float(value) for value in variances)
            anisotropy = (major - minor) / (major + minor) if major > 0 else 0.0
            stable = anisotropy > 1e-12 and anisotropy >= minimum_anisotropy
            angle = math.degrees(math.atan2(vectors[0, 1], vectors[0, 0])) % 180 if stable else None
            item.pop("pose", None)
            item["metrics"].update(
                center_x=float(center[0]), center_y=float(center[1]),
                angle=angle, pca_anisotropy=anisotropy,
            )
            item["geometry"]["principal_axes"] = {
                "center": center.tolist(),
                "directions": vectors.tolist(),
                "variances": variances.tolist(),
                "sample_count": len(points),
                "orientation_valid": stable,
            }
            measured.append(item)
            if stable:
                oriented.append(item)
            if len(measured) <= draw_limit:
                objects["Boundary samples"].append(
                    graphic_object("polyline", points, (70, 80, 235), closed=True)
                )
                objects["Principal axes"].append(graphic_object("marker", [center], (215, 105, 255)))
                if stable:
                    for vector, variance, color in zip(vectors, variances, ((65, 225, 85), (235, 210, 65))):
                        offset = vector * (axis_scale * math.sqrt(variance))
                        objects["Principal axes"].append(
                            graphic_object("polyline", [center - offset, center + offset], color)
                        )

        outputs = {
            "collection": {**collection, "count": len(measured), "items": measured},
            "oriented": {**collection, "count": len(oriented), "items": oriented},
            "count": len(measured), "oriented_count": len(oriented), "overlay": NO_VALUE,
        }
        contexts = dict.fromkeys(("collection", "oriented", "count", "oriented_count"), context)
        drawings = {
            name: GraphicDrawing(tuple(contents), "collection", from_output=True)
            for name, contents in objects.items() if contents
        }
        if image is not None and drawings:
            overlay = overlay_image(image)
            x, y = collection.get("origin", [0, 0])
            to_local = np.float64([[1, 0, -x], [0, 1, -y], [0, 0, 1]])
            for drawing in drawings.values():
                for obj in drawing.objects:
                    draw_object(overlay, obj, to_local)
            outputs["overlay"] = overlay
            contexts["overlay"] = self.input_payloads["image"]
        return Result(
            outputs, payloads=contexts, drawings=drawings,
            message=f"{len(oriented)}/{len(measured)} contours with stable principal axes",
        )
