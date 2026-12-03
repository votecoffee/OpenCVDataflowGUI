"""Native stroke-width text proposals with bounded worker execution."""

import copy
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .core import Port, Result
from .graphics_layers import GraphicDrawing, graphic_box
from .images import format_image, opencv_image
from .managed_process import ManagedProcess
from .parameter_validation import NumericRange, ValidationError
from .processing import ImageTool, image_value
from .selection import selection_mask

POLARITIES = {
    "dark on light": ("dark",),
    "light on dark": ("bright",),
    "both": ("dark", "bright"),
}
OUTPUTS = ("components", "regions")
MAX_SOURCE_PIXELS = 16_777_216
MAX_WORK_PIXELS = 1_048_576
MAX_WORK_AXIS = 2048
MAX_NATIVE_ROWS = 8192
MAX_OUTPUT_ROWS = 256
WORKER = Path(__file__).with_name("text_swt_worker.py").resolve()


def native_regions(patch, polarities, timeout, cancelled):
    if cancelled():
        raise InterruptedError("Stroke-width detection cancelled")
    if not hasattr(getattr(cv2, "text", None), "detectTextSWT"):
        raise ValidationError("Stroke-width detection requires OpenCV contrib text")
    with TemporaryDirectory(prefix="dataflow-swt-") as directory:
        work = Path(directory)
        np.save(work / "image.npy", patch, allow_pickle=False)
        worker = ManagedProcess(
            [sys.executable, "-I", str(WORKER), ",".join(polarities), str(MAX_NATIVE_ROWS)],
            work,
            os.environ.copy(),
            memory_limit=1024**3,
        )
        try:
            status = worker.wait(timeout, cancelled)
            if status:
                detail = [
                    line
                    for line in worker.tail().strip().splitlines()
                    if line and not line.startswith("DATAFLOW_CHILD_PID=")
                ]
                suffix = f" {detail[-1]}" if detail else ""
                raise ValidationError(f"Stroke-width worker failed (exit {status}).{suffix}")
        except TimeoutError as exc:
            raise TimeoutError("Stroke-width detection timed out") from exc
        except InterruptedError as exc:
            raise InterruptedError("Stroke-width detection cancelled") from exc
        finally:
            worker.close()
        path = work / "result.npz"
        if not path.is_file() or path.stat().st_size > 1_048_576:
            raise ValidationError("Stroke-width worker returned a missing or oversized result")
        with np.load(path, allow_pickle=False) as data:
            expected = {f"{polarity}_{key}" for polarity in polarities for key in OUTPUTS}
            if set(data.files) != expected:
                raise ValidationError("Stroke-width worker returned unexpected output records")
            return {
                key: {polarity: data[f"{polarity}_{key}"] for polarity in polarities}
                for key in OUTPUTS
            }


def selected_regions(native, rectangle, integral, maximum):
    x_offset, y_offset, width, height = rectangle
    by_box = {}
    counts = {"native": 0, "invalid": 0, "outside_selection": 0}
    for polarity, boxes in native.items():
        if boxes.ndim != 2 or boxes.shape[1] != 4 or len(boxes) > MAX_NATIVE_ROWS:
            raise ValidationError("Stroke-width worker returned an invalid box table")
        if boxes.dtype != np.int32:
            raise ValidationError("Stroke-width boxes must use native integer coordinates")
        counts["native"] += len(boxes)
        for row in boxes:
            x, y, delta_x, delta_y = map(int, row)
            # OpenCV 5.0.0 stores differences of inclusive pixel extrema.
            right, bottom = x + delta_x + 1, y + delta_y + 1
            if (
                delta_x < 1
                or delta_y < 1
                or not (0 <= x < right <= width and 0 <= y < bottom <= height)
            ):
                counts["invalid"] += 1
                continue
            w, h = right - x, bottom - y
            if integral is not None:
                support = (
                    integral[bottom, right]
                    - integral[y, right]
                    - integral[bottom, x]
                    + integral[y, x]
                )
                if support != w * h:
                    counts["outside_selection"] += 1
                    continue
            bounds = (x + x_offset, y + y_offset, w, h)
            by_box.setdefault(bounds, set()).add(polarity)
    ordered = sorted(by_box, key=lambda box: (box[1], box[0], box[3], box[2]))
    items = []
    for index, box in enumerate(ordered[:maximum]):
        left, top, w, h = box
        right, bottom = left + w - 1, top + h - 1
        items.append(
            {
                "id": index,
                "bounds": list(box),
                "center": [(left + right) / 2, (top + bottom) / 2],
                "corners": [[left, top], [right, top], [right, bottom], [left, bottom]],
                "polarities": sorted(by_box[box]),
            }
        )
    counts["selected"] = len(ordered)
    counts["truncated"] = len(ordered) > len(items)
    return items, counts


class StrokeWidthText(ImageTool):
    type_id, title = "cv.text_swt", "Detect stroke-width text"
    category, block_type, subtype = "Inspection", "Inspection", "Text inspection"
    description = "Detect grouped text and character boxes with OpenCV's stroke-width transform."
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("regions", "data"),
        Port("components", "data"),
        Port("count", "number"),
        Port("component_count", "number"),
        Port("report", "data"),
    )
    defaults = {
        "polarity": "dark on light",
        "minimum_count": 1,
        "maximum_regions": 128,
        "timeout_seconds": 8.0,
    }
    parameter_choices = {"polarity": tuple(POLARITIES)}
    parameter_ranges = {
        "minimum_count": NumericRange(0, MAX_OUTPUT_ROWS, whole=True),
        "maximum_regions": NumericRange(1, MAX_OUTPUT_ROWS, whole=True),
        "timeout_seconds": NumericRange(0.2, 60),
    }
    parameter_help = {
        "polarity": "Choose foreground contrast. Both runs one detector pass for each polarity.",
        "minimum_count": "Fewest grouped regions required to pass. Zero allows an empty result.",
        "maximum_regions": "Maximum rows per box output. Truncation fails the inspection.",
        "timeout_seconds": "Time allowed for the isolated detection worker.",
    }
    input_help = {
        "image": "Gray or color, converted to BGR8. Source pixels are preserved.",
        "mask": "Limit work to the selection bounds. Retain boxes fully supported by the mask.",
        "region": "Intersect with the mask and retain boxes fully inside the resulting selection.",
    }
    output_help = {
        "regions": "Grouped text boxes on the source grid in OCR region format.",
        "components": "Character boxes retained by native text chaining, in the same OCR format.",
        "count": "Number of emitted grouped text boxes.",
        "component_count": "Number of emitted character boxes.",
        "report": "Box counts, invalid boxes, truncation, polarity, and work bounds.",
    }
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["minimum_count"] > p["maximum_regions"]:
            raise ValidationError(
                "Minimum count exceeds the output limit", "minimum_count", "maximum_regions"
            )

    def process(self, inputs):
        source = inputs["image"]
        height, width = source.shape[:2]
        if width * height > MAX_SOURCE_PIXELS:
            raise ValidationError(
                "Stroke-width detection accepts up to 16.8 million source pixels", "image"
            )
        selection = selection_mask(inputs, source)
        rectangle = (0, 0, width, height) if selection is None else cv2.boundingRect(selection)
        x, y, cols, rows = rectangle
        p = self.parameters
        integral = None
        raw = {key: {} for key in OUTPUTS}
        if cols and rows:
            if (
                min(cols, rows) < 12
                or max(cols, rows) > MAX_WORK_AXIS
                or cols * rows > MAX_WORK_PIXELS
            ):
                raise ValidationError(
                    "SWT needs at least 12 × 12 and at most 1,048,576 pixels. "
                    "Keep each axis at or below 2,048 pixels.",
                    "image",
                    "mask",
                    "region",
                )
            crop = source[y : y + rows, x : x + cols]
            pixels = image_value(crop, (np.uint8, np.uint16, np.float32))
            if pixels.dtype == np.float32 and (pixels.min() < 0 or pixels.max() > 1):
                raise ValidationError("Float images must use intensity values in [0, 1]", "image")
            patch = format_image(opencv_image(crop), "bgr", "uint8")
            raw = native_regions(
                patch,
                POLARITIES[p["polarity"]],
                float(p["timeout_seconds"]),
                self._cancelled,
            )
            if selection is not None:
                local_mask = selection[y : y + rows, x : x + cols]
                integral = cv2.integral(np.uint8(local_mask != 0), sdepth=cv2.CV_32S)
        return self.publish(source, rectangle, integral, raw)

    def publish(self, source, rectangle, integral, raw):
        p = self.parameters
        context = copy.deepcopy(self.input_payloads["image"])
        size = [source.shape[1], source.shape[0]]
        outputs = {"image": source}
        report = {"polarity": p["polarity"], "working_rectangle": list(rectangle)}
        for key in OUTPUTS:
            items, counters = selected_regions(
                raw[key], rectangle, integral, int(p["maximum_regions"])
            )
            outputs[key] = {
                "model": "ocr_regions_v1",
                "items": items,
                "image_size": size,
                "context": context,
            }
            report[key] = counters

        count = len(outputs["regions"]["items"])
        components = len(outputs["components"]["items"])
        reasons = []
        if count < p["minimum_count"]:
            reasons.append(
                {"code": "text_swt.count", "message": "Fewer grouped text regions than requested"}
            )
        if any(report[key]["truncated"] for key in OUTPUTS):
            reasons.append(
                {"code": "text_swt.truncated", "message": "Text boxes exceed the output limit"}
            )
        colors = {
            "components": (20, 195, 245),
            "regions": (50, 80, 240) if reasons else (70, 220, 140),
        }
        drawings = {}
        if self.generate_graphics:
            for key in OUTPUTS:
                if outputs[key]["items"]:
                    drawings[f"SWT {key}"] = GraphicDrawing(
                        tuple(
                            graphic_box(*item["bounds"], colors[key])
                            for item in outputs[key]["items"]
                        )
                    )
        return Result(
            {**outputs, "count": count, "component_count": components, "report": report},
            payloads={key: context for key in OUTPUTS},
            drawings=drawings,
            passed=not reasons,
            fail_reasons=reasons,
            message=f"{count} text groups, {components} characters",
        )
