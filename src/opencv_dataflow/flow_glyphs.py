"""Display dense motion as reusable vector graphics on the index raster."""

import cv2
import numpy as np

from .core import Block, Port, Result
from .features import overlay_image
from .flow_files import MAX_PIXELS, check_use
from .flow_warp import flow_field, same_grid
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .processing import image_value
from .selection import SELECTION_INPUTS, selection_mask


class DrawDenseFlow(Block):
    type_id, title = "cv.draw_flow", "Draw dense flow vectors"
    category = block_type = "Image processing"
    subtype = "Video processing"
    description = "Draw signed displacement vectors on a grid using an optional support mask or region."
    inputs = (*SELECTION_INPUTS, Port("flow", "any"))
    outputs = (Port("overlay"), Port("report", "data"))
    defaults = {
        "step": 16,
        "scale": 3.0,
        "minimum_motion": 0.25,
        "maximum_motion": 4096.0,
        "max_vectors": 2048,
        "style": "arrow",
        "color_mode": "direction",
        "thickness": 1,
    }
    parameter_choices = {"style": ("arrow", "line"), "color_mode": ("direction", "yellow")}
    parameter_ranges = {
        "step": NumericRange(1, 512, whole=True),
        "scale": NumericRange(0.1, 20),
        "minimum_motion": NumericRange(0, 16384),
        "maximum_motion": NumericRange(0.001, 16384),
        "max_vectors": NumericRange(1, 8192, whole=True),
        "thickness": NumericRange(1, 8, whole=True),
    }
    parameter_help = {
        "step": "Pixel spacing on the source grid, starting half a step from its origin.",
        "scale": "Multiply the displayed vector length. Does not change the input field.",
        "minimum_motion": "Hide zero vectors and lengths below this many local pixels.",
        "maximum_motion": "Reject vectors longer than this many local pixels.",
        "max_vectors": "Evenly subsample the eligible vectors in raster order at this limit.",
        "color_mode": "Direction uses hue by signed angle. Yellow uses one color.",
    }
    input_help = {
        "image": "Display image on the field's index grid. The overlay is an 8-bit BGR preview.",
        "flow": "DenseFlow or floating H×W×2 vectors. Each sample is local pixel displacement.",
        "mask": "Matching uint8 support or selection mask. Filters vector origins.",
        "region": "Optional selection on the index raster. Filters vector origins.",
    }
    preview_safe = process_inputs_readonly = parallel_safe = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["minimum_motion"] > p["maximum_motion"]:
            raise ValidationError(
                "Minimum motion must not exceed maximum motion", "minimum_motion", "maximum_motion"
            )

    def process(self, inputs):
        source, flow = inputs["image"], inputs["flow"]
        height, width = image_value(source).shape[:2]
        if height * width > MAX_PIXELS:
            raise ValidationError("Dense flow drawings are limited to 2.1M pixels")
        shape = (height, width)
        source_grid, flow_grid = (self.input_payloads[name] for name in ("image", "flow"))
        same_grid(source_grid, flow_grid, "Image")
        association = flow_grid.get("flow_association", {})
        direction = association.get("direction")
        check_use(
            flow, flow_grid,
            source if direction == "source_to_target" else None,
            source if direction == "target_to_source" else None,
            source_grid, source_grid, direction or "source_to_target",
        )
        p = self.parameters
        vectors, valid = flow_field(flow, shape, float(p["maximum_motion"]), "Flow", flow_grid)
        if "mask" in inputs:
            same_grid(self.input_payloads["mask"], source_grid, "Mask")
        mask = selection_mask(inputs, source)
        if mask is not None:
            valid &= mask != 0
        step = int(p["step"])
        samples = np.s_[step // 2::step, step // 2::step]
        sampled_vectors = vectors[samples]
        magnitude = np.hypot(sampled_vectors[..., 0], sampled_vectors[..., 1])
        eligible = valid[samples] & (magnitude > 0)
        eligible &= (magnitude >= p["minimum_motion"]) & (magnitude <= p["maximum_motion"])
        y, x = np.nonzero(eligible)
        count = len(x)
        overlay = ImageArray(overlay_image(source), "bgr")
        drawings = {}
        drawn = 0
        if self.generate_graphics and count:
            drawn = min(count, int(p["max_vectors"]))
            indices = np.linspace(0, count - 1, drawn, dtype=int)
            x, y = x[indices], y[indices]
            offsets = sampled_vectors[y, x]
            points = np.column_stack((x * step + step // 2, y * step + step // 2))
            ends = points + float(p["scale"]) * offsets
            colors = np.broadcast_to((0, 230, 255), (drawn, 3))
            if p["color_mode"] == "direction":
                angle = np.degrees(np.arctan2(offsets[:, 1], offsets[:, 0])) % 360
                hsv = np.full((drawn, 1, 3), 255, np.uint8)
                hsv[:, 0, 0] = np.rint(angle / 2).astype(np.uint8) % 180
                colors = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[:, 0]
            kind = "arrow" if p["style"] == "arrow" else "polyline"
            objects = tuple(
                graphic_object(kind, (point, end), tuple(map(int, color)), thickness=int(p["thickness"]))
                for point, end, color in zip(points, ends, colors, strict=True)
            )
            drawings["Dense motion vectors"] = GraphicDrawing(objects)
            identity = np.eye(3)
            for glyph in objects:
                draw_object(overlay, glyph, identity)
        return Result(
            {"overlay": overlay, "report": {"eligible_vectors": count, "drawn_vectors": drawn, "step": step}},
            drawings=drawings,
            message=f"{drawn} of {count} motion vectors drawn",
        )
