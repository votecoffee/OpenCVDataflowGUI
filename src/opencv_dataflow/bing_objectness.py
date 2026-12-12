"""Source-grid object proposals from the pinned OpenCV BING model."""

import hashlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .core import Port, Result
from .graphics_layers import GraphicDrawing, graphic_box
from .managed_process import ManagedProcess
from .ml_common import local_path
from .objects import collection
from .parameter_validation import NumericRange, ValidationError
from .processing import ImageTool
from .region_proposals import box_item
from .segmentation import bgr8
from .selection import SELECTION_INPUTS, contains, selection_mask

MODEL_REVISION = "755e50675d97db9b7d449d8bd6b09888646f6c6e"
MODEL_DIR = Path(__file__).with_name("models") / "bing"
MODEL_FILES = {
    "ObjNessB2W8HSV.idx.yml.gz": "371eca212f3453bea69dd725339d83a733290d081ff1e0a3b127bd41bec40173",
    "ObjNessB2W8HSV.wS1.yml.gz": "e9c2856a4569400871eac10c4b8f8646221cbcf003e993c3b3f6464ed7f8c5a8",
    "ObjNessB2W8HSV.wS2.yml.gz": "504b1549771a471c01157a620580855399d13da502e2a847dd31308f03913f82",
    "ObjNessB2W8I.idx.yml.gz": "20619776b70b102b28dffc8f8a428701199f08382357444939f15bad8a8e188b",
    "ObjNessB2W8I.wS1.yml.gz": "dfa805f962a921c62278ff214bdf67fa97d41d6c0b87b1243481c8f69b32b57f",
    "ObjNessB2W8I.wS2.yml.gz": "a235c9c487cf3cfcb0434ab2ee5a747c8656ae2c60ea6a7fc47b089e7e93cf11",
    "ObjNessB2W8MAXBGR.idx.yml.gz": (
        "c7951b18070a58a34416bb0849735d8bf51562be921b45f343a4e6f9f4250974"
    ),
    "ObjNessB2W8MAXBGR.wS1.yml.gz": (
        "a71b5c719cd32ef8169f790c47153720e3008bdfb2c7405f97b84ab19e48f7d3"
    ),
    "ObjNessB2W8MAXBGR.wS2.yml.gz": (
        "3974d58a5be3df7ae65158be488ca7f87393eaaa045cf4724566d92d1ff30920"
    ),
}
WORKER = Path(__file__).with_name("bing_objectness_worker.py").resolve()
MAX_NATIVE_BOXES = 27_000


def stage_model(original, destination):
    destination.mkdir()
    for name, checksum in MODEL_FILES.items():
        path = original / name
        if not path.is_file():
            raise ValidationError(f"BING model file is missing: {name}", "training_path")
        try:
            with path.open("rb") as stream:
                data = stream.read(1024)
        except OSError as exc:
            raise ValidationError(f"Cannot read BING model file: {name}", "training_path") from exc
        if len(data) >= 1024 or hashlib.sha256(data).hexdigest() != checksum:
            raise ValidationError(
                f"BING model differs from the qualified OpenCV 5.0.0 asset: {name}", "training_path"
            )
        (destination / name).write_bytes(data)


def propose(image, original, radius, timeout, cancelled):
    if cancelled():
        raise InterruptedError("BING objectness cancelled")
    if not hasattr(getattr(cv2, "saliency", None), "ObjectnessBING_create"):
        raise ValidationError("BING objectness requires OpenCV contrib saliency")
    with TemporaryDirectory(prefix="dataflow-bing-") as temporary:
        work = Path(temporary)
        stage_model(original, work / "model")
        np.save(work / "image.npy", image, allow_pickle=False)
        worker = ManagedProcess(
            [sys.executable, "-I", str(WORKER), str(radius)],
            work,
            os.environ.copy(),
            memory_limit=1024**3,
        )
        try:
            status = worker.wait(timeout, cancelled)
            if status:
                raise ValidationError(
                    f"BING worker failed (exit {status}). {worker.tail().strip()}"
                )
        except TimeoutError as exc:
            raise TimeoutError("BING objectness timed out") from exc
        finally:
            worker.close()
        result = work / "proposals.npz"
        if not result.is_file() or result.stat().st_size > 1024**2:
            raise ValidationError("BING worker output is missing or exceeds 1 MiB")
        with np.load(result, allow_pickle=False) as archive:
            boxes, scores = archive["boxes"], archive["scores"]
    if (
        boxes.dtype != np.int32
        or scores.ndim != 1
        or boxes.shape != (scores.size, 4)
        or scores.dtype != np.float32
        or scores.size > MAX_NATIVE_BOXES
        or not np.isfinite(scores).all()
    ):
        raise ValidationError("OpenCV returned invalid BING boxes or scores")
    return boxes, scores


def select_proposals(boxes, scores, width, height, selection, ordering, minimum, limit):
    indices = (
        np.argsort(-scores, kind="stable") if ordering == "native_score" else range(len(scores))
    )
    items, proposals = [], []
    for index in indices:
        score = float(scores[index])
        if score < minimum:
            continue
        left, top, right, bottom = map(int, boxes[index])
        # OpenCV returns one-based inclusive extrema. Result rectangles are zero-based XYWH.
        x0, y0 = max(0, left - 1), max(0, top - 1)
        x1, y1 = min(width, right), min(height, bottom)
        if x1 <= x0 or y1 <= y0:
            continue
        item = box_item(len(items) + 1, x0, y0, x1, y1)
        metrics = item["metrics"]
        if not contains(selection, (metrics["center_x"], metrics["center_y"])):
            continue
        metrics["strength"] = score
        items.append(item)
        proposals.append(
            {
                "rank": len(items),
                "native_rank": int(index) + 1,
                "bounds": item["geometry"]["bounds"],
                "score": score,
            }
        )
        if len(items) == limit:
            break
    return items, proposals


class BingObjectness(ImageTool):
    type_id, title, subtype = "inspect.bing_objectness", "BING objectness proposals", "Segmentation"
    category = block_type = "Inspection"
    description = "Propose source-image rectangles with the bundled OpenCV BING model."
    inputs = SELECTION_INPUTS
    outputs = (
        Port("image"),
        Port("collection", "data"),
        Port("proposals", "data"),
        Port("count", "number"),
        Port("report", "data"),
    )
    project_path_parameters = ("training_path",)
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {
        "training_path": "",
        "suppression_radius": 2,
        "ordering": "model_order",
        "minimum_native_score": 0.0,
        "max_boxes": 128,
        "preview_count": 12,
        "timeout_seconds": 15.0,
    }
    parameter_choices = {"ordering": ("model_order", "native_score")}
    parameter_ranges = {
        "suppression_radius": NumericRange(0, 16, whole=True),
        "minimum_native_score": NumericRange(0),
        "max_boxes": NumericRange(1, 2048, whole=True),
        "preview_count": NumericRange(0, 100, whole=True),
        "timeout_seconds": NumericRange(0.05, 120),
    }
    parameter_help = {
        "training_path": "Leave blank for the bundled model, or supply the same nine "
        "OpenCV 5.0.0 model files in a local folder.",
        "suppression_radius": "Native NSS radius in feature-window cells.",
        "ordering": "Model order preserves OpenCV's proposal sequence. Native score sorts "
        "the paired scores from high to low. These are rank-derived values.",
        "minimum_native_score": "Keep windows at or above this raw BING score.",
        "max_boxes": "Return up to this many boxes after the selection and score filters.",
        "preview_count": "Draw up to this many accepted boxes. Zero hides proposal graphics.",
        "timeout_seconds": "Maximum wait for the isolated OpenCV worker.",
    }
    input_help = {
        "image": "8-bit gray or color image, 16–4096 pixels per axis and at most 1,048,576 pixels.",
        "mask": "Keep proposals centered in the selected pixels.",
        "region": "Keep proposals centered in this region and any connected mask.",
    }
    output_help = {
        "image": "Original image with drawable result graphics.",
        "collection": "Boxes in the input's pixel frame, sortable by native score (Strength).",
        "proposals": "Zero-based XYWH bounds, selected rank, original rank, and native score.",
        "report": "Model revision, selected ordering and proposal counts.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["training_path"], str):
            raise ValidationError("Choose a local BING training folder", "training_path")

    def process(self, inputs):
        source = inputs["image"]
        height, width = source.shape[:2]
        if min(height, width) < 16 or max(height, width) > 4096 or height * width > 1_048_576:
            raise ValidationError(
                "BING requires 16–4096 pixels per axis and at most 1,048,576 pixels"
            )
        selection = selection_mask(inputs, source)
        p = self.parameters
        path = local_path(self, p["training_path"]) if p["training_path"].strip() else MODEL_DIR
        boxes, scores = propose(
            bgr8(source),
            path,
            int(p["suppression_radius"]),
            float(p["timeout_seconds"]),
            self._cancelled,
        )
        items, proposals = select_proposals(
            boxes,
            scores,
            width,
            height,
            selection,
            p["ordering"],
            float(p["minimum_native_score"]),
            int(p["max_boxes"]),
        )
        graphics = ()
        if self.generate_graphics:
            graphics = tuple(
                graphic_box(*row["bounds"], (55, 210, 255))
                for row in proposals[: int(p["preview_count"])]
            )
        return Result(
            {
                "image": source,
                "collection": collection("boxes", items, source, self.input_payloads["image"]),
                "proposals": proposals,
                "count": len(items),
                "report": {
                    "model_revision": MODEL_REVISION,
                    "ordering": p["ordering"],
                    "native_count": len(boxes),
                    "returned_count": len(items),
                },
            },
            drawings={"BING proposals": GraphicDrawing(graphics, source="image", from_output=True)}
            if graphics
            else {},
            message=f"{len(items)} BING proposals",
        )
