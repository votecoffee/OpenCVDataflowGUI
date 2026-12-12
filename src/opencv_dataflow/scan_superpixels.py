"""Native ScanSegment superpixels with bounded execution and output selection."""

import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .core import Port, Result
from .images import image_format
from .managed_process import ManagedProcess
from .parameter_validation import NumericRange, ValidationError
from .processing import ImageTool, image_value
from .region_proposals import segmentation_image
from .selection import selection_mask
from .superpixels import selected_superpixel_maps

MAX_PIXELS = 2_100_000
WORKER = Path(__file__).with_name("scan_superpixels_worker.py").resolve()


def native_scan(lab, settings, cancelled):
    if cancelled():
        raise InterruptedError("ScanSegment cancelled")
    if not hasattr(getattr(cv2, "ximgproc", None), "createScanSegment"):
        raise ValidationError("ScanSegment requires OpenCV contrib ximgproc")
    native_keys = ("target_count", "slices", "merge_small", "thick_boundaries")
    configuration = json.dumps({key: settings[key] for key in native_keys}, allow_nan=False)
    with TemporaryDirectory(prefix="dataflow-scansegment-") as directory:
        work = Path(directory)
        np.save(work / "image.npy", lab, allow_pickle=False)
        worker = ManagedProcess(
            [sys.executable, "-I", str(WORKER), configuration],
            work,
            os.environ.copy(),
            memory_limit=1024**3,
        )
        try:
            status = worker.wait(float(settings["timeout_seconds"]), cancelled)
            if status:
                lines = [
                    row
                    for row in worker.tail().strip().splitlines()
                    if row and not row.startswith("DATAFLOW_CHILD_PID=")
                ]
                detail = f" {lines[-1]}" if lines else ""
                raise ValidationError(f"ScanSegment worker failed (exit {status}).{detail}")
        except TimeoutError as exc:
            raise TimeoutError("ScanSegment worker timed out") from exc
        finally:
            worker.close()
        result_path = work / "result.npz"
        if not result_path.is_file() or result_path.stat().st_size > 5 * MAX_PIXELS + 65_536:
            raise ValidationError("ScanSegment worker returned a missing or oversized result")
        with np.load(result_path, allow_pickle=False) as result:
            return (
                result["labels"],
                result["boundaries"],
                int(result["native_count"]),
                float(result["native_ms"]),
            )


class SuperpixelsScan(ImageTool):
    type_id, title, subtype = "cv.scan_superpixels", "ScanSegment superpixels", "Segmentation"
    description = "Partition a color image into superpixels using OpenCV’s scan-based clustering."
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("labels"),
        Port("boundaries", visual_type="mask"),
        Port("count", "integer"),
        Port("report", "data"),
    )
    defaults = {
        "target_count": 160,
        "slices": 1,
        "merge_small": True,
        "thick_boundaries": False,
        "timeout_seconds": 15.0,
    }
    parameter_ranges = {
        "target_count": NumericRange(1, 10_000, whole=True),
        "slices": NumericRange(-1, 32, whole=True),
        "timeout_seconds": NumericRange(0.1, 120),
    }
    parameter_help = {
        "target_count": "Desired number of superpixels. "
        "The actual count depends on the image and merge setting.",
        "slices": "Native processing slices. −1 uses OpenCV’s thread default in the worker. "
        "One slice gives repeatable label numbering on the same input.",
        "merge_small": "Merge smaller clusters toward the target count with native watershed.",
        "thick_boundaries": "Use the thicker native boundary mask.",
        "timeout_seconds": "Time allowed for the isolated native worker, including its startup.",
    }
    input_help = {
        "image": "uint8 gray, RGB, BGR or Lab. ScanSegment works in Lab.",
        "mask": "Limit published labels and boundaries to the selected pixels.",
        "region": "Intersect the source-grid region with the optional mask. "
        "Segmentation uses the full image.",
    }
    output_help = {
        "labels": "Positive int32 superpixel IDs. Zero marks excluded or unassigned pixels.",
        "boundaries": "Native uint8 contour mask clipped to the output selection.",
        "count": "Distinct positive label IDs present in the output selection.",
        "report": "Requested count, full and selected counts, unassigned pixels, and native time.",
    }
    payload_reference = "image"
    process_inputs_readonly = preview_safe = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.preview_output = "boundaries"

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if int(p["slices"]) == 0:
            raise ValidationError(
                "Slices must be −1 (automatic) or a positive whole number", "slices"
            )
        for field in ("merge_small", "thick_boundaries"):
            if type(p[field]) is not bool:
                raise ValidationError(
                    f"{field.replace('_', ' ').capitalize()} must be boolean", field
                )

    def process(self, inputs):
        source = inputs["image"]
        height, width = source.shape[:2]
        if min(width, height) < 3 or width * height > MAX_PIXELS:
            raise ValidationError("ScanSegment needs at least 3 × 3 and at most 2.1 million pixels")
        p = self.parameters
        target = int(p["target_count"])
        if target > width * height:
            raise ValidationError("Target count exceeds the number of input pixels", "target_count")
        if image_format(source) == "lab":
            lab = image_value(source, (np.uint8,))
            if lab.ndim != 3 or lab.shape[2] != 3:
                raise ValidationError("Lab input must have three channels", "image")
        else:
            bgr = segmentation_image(source)
            if bgr.ndim == 2:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
        selection = selection_mask(inputs, source)
        selected_pixels = width * height if selection is None else cv2.countNonZero(selection)
        if selected_pixels == 0:
            labels = np.zeros((height, width), np.int32)
            return Result(
                self.outputs_for(
                    labels, np.zeros_like(labels, dtype=np.uint8), selection, target, None, None, 0
                ),
                message="Empty selection",
            )

        labels, boundaries, native_count, native_ms = native_scan(lab, p, self._cancelled)
        merge = p["merge_small"]
        if (
            labels.shape != (height, width)
            or labels.dtype != np.int32
            or labels.min() < -int(merge)
            or labels.max() > width * height - int(merge)
            or boundaries.shape != labels.shape
            or boundaries.dtype != np.uint8
            or not 0 <= native_count <= width * height
            or not math.isfinite(native_ms)
            or native_ms < 0
        ):
            raise ValidationError("OpenCV returned an invalid ScanSegment result")
        if merge:
            labels += 1  # Merged maps are zero-based with -1 for unassigned pixels.
        outputs = self.outputs_for(
            labels, boundaries, selection, target, native_count, native_ms, selected_pixels
        )
        count = outputs["count"]
        return Result(
            outputs,
            passed=count > 0,
            fail_reasons=[] if count else ["scansegment_no_assigned_superpixels"],
            message=f"{count} selected superpixels · {target} requested",
        )

    @staticmethod
    def outputs_for(
        labels, boundaries, selection, target, native_count, native_ms, selected_pixels
    ):
        image_count = int(np.unique(labels[labels > 0]).size) if selection is not None else None
        outputs = selected_superpixel_maps(labels, boundaries, selection)
        outputs["report"] = {
            "target_count": target,
            "native_reported_count": native_count,
            "image_count": outputs["count"] if image_count is None else image_count,
            "selected_count": outputs["count"],
            "selected_pixels": selected_pixels,
            "unassigned_pixels": selected_pixels - int(np.count_nonzero(labels)),
            "native_ms": native_ms,
        }
        return outputs
