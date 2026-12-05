"""Pinned local SCRFD inference with ticketed boxes and landmark graphics."""

import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .core import Block, Port, Result
from .external_python import isolated_python
from .graphics_layers import GraphicDrawing, graphic_circle, graphic_object
from .images import convert_depth
from .ml_common import local_path
from .model_contracts import model_bytes, revision
from .objects import collection
from .parameter_validation import NumericRange, ValidationError
from .processing import image_value
from .selection import contains, selection_mask

RUNTIME_ENV = "OPENCV_DATAFLOW_INSIGHTFACE_PYTHON"
_POINTS = ("left_eye", "right_eye", "nose", "left_mouth_corner", "right_mouth_corner")
_COLOR = (60, 230, 120)


def _interpreter():
    return isolated_python(RUNTIME_ENV, "insightface-cpu", "InsightFace")


def _worker(image, raw, settings, timeout):
    executable = _interpreter()
    script = Path(__file__).with_name("insightface_worker.py").resolve()
    with TemporaryDirectory(prefix="opencv-dataflow-insightface-") as directory:
        root = Path(directory)
        np.save(root / "input.npy", image, allow_pickle=False)
        (root / "model.onnx").write_bytes(raw)
        (root / "request.json").write_text(json.dumps(settings), encoding="utf-8")
        try:
            run = subprocess.run(
                [str(executable), "-I", str(script)],
                cwd=root,
                capture_output=True,
                timeout=timeout,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as exc:
            raise ValidationError("InsightFace worker timed out", "timeout_seconds") from exc
        if run.returncode:
            detail = run.stderr.decode("utf-8", errors="replace").strip()[-1200:]
            raise ValidationError(f"InsightFace worker exited with code {run.returncode}. {detail}")
        with (root / "response.json").open("rb") as stream:
            reply = stream.read(256 * 1024 + 1)
        if len(reply) > 256 * 1024:
            raise ValidationError("InsightFace worker response exceeds 256 KiB")
        return json.loads(reply)


class InsightFaceDetect(Block):
    type_id, title = "ml.insightface_detect", "Detect faces and landmarks (InsightFace)"
    category, block_type, subtype = "ML", "ML", "Face detection"
    description = "Run pinned SCRFD weights on CPU and map boxes and landmarks to the source image."
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    preview_safe = False
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("collection", "data"),
        Port("count", "integer"),
        Port("report", "data"),
    )
    project_path_parameters = ("model_path",)

    @property
    def project_asset_parameters(self):
        """Bundle project-contained fixtures and rebase references to external weights."""
        value = self.parameters.get("model_path")
        if isinstance(value, str) and value:
            path = Path(os.path.normpath(value))
            if path.is_absolute() or path.anchor or ".." in path.parts:
                return Block.project_asset_parameters
        return (*Block.project_asset_parameters, "model_path")

    defaults = {
        "model_path": "",
        "model_sha256": "",
        "input_width": 640,
        "input_height": 640,
        "minimum_confidence": 0.5,
        "nms_threshold": 0.4,
        "minimum_faces": 1,
        "maximum_faces": 64,
        "threads": 1,
        "timeout_seconds": 90.0,
    }
    parameter_ranges = {
        "input_width": NumericRange(128, 1024, whole=True),
        "input_height": NumericRange(128, 1024, whole=True),
        "minimum_confidence": NumericRange(0.01, 1),
        "nms_threshold": NumericRange(0, 1),
        "minimum_faces": NumericRange(0, 128, whole=True),
        "maximum_faces": NumericRange(1, 128, whole=True),
        "threads": NumericRange(1, 8, whole=True),
        "timeout_seconds": NumericRange(1, 180),
    }
    parameter_help = {
        "model_path": "Local SCRFD ONNX file with six, nine, ten, or fifteen ordered heads.",
        "model_sha256": "SHA-256 of the trusted local model file.",
        "input_width": "Network width for a dynamic export. Fixed exports supply their own width.",
        "input_height": "Network height for a dynamic export. Fixed exports provide height.",
        "minimum_confidence": "Keep scores at or above this confidence before native NMS.",
        "nms_threshold": "Intersection-over-union cutoff for native duplicate suppression.",
        "minimum_faces": "Required count after selection. Zero allows an empty result to pass.",
        "maximum_faces": "Return at most this many faces in confidence order.",
        "threads": "ONNX Runtime CPU threads within the worker.",
        "timeout_seconds": "Time limit for process startup, model load and inference.",
    }
    input_help = {
        "image": "Grayscale or color image, converted to uint8 BGR for inference.",
        "mask": "Keep detections whose box centers fall in nonzero mask pixels.",
        "region": "Keep detections whose box centers fall in the region and any wired mask.",
    }
    output_help = {
        "image": "Source image with its original encoding and payload.",
        "collection": "Source-grid face boxes and optional named landmarks for each face.",
        "report": "Model identity, inference provider, and source-to-network preprocessing.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["model_path"], str) or not p["model_path"].lower().endswith(".onnx"):
            raise ValidationError("Choose a local SCRFD ONNX model", "model_path")
        if not isinstance(p["model_sha256"], str) or not re.fullmatch(
            r"[a-fA-F0-9]{64}", p["model_sha256"]
        ):
            raise ValidationError("Enter the model's 64-digit SHA-256", "model_sha256")
        if int(p["input_width"]) % 32 or int(p["input_height"]) % 32:
            raise ValidationError(
                "Choose input axes divisible by 32", "input_width", "input_height"
            )
        if p["minimum_faces"] > p["maximum_faces"]:
            raise ValidationError("Minimum faces exceeds maximum faces", "minimum_faces")

    def process(self, inputs):
        source, p = inputs["image"], self.parameters
        height, width = source.shape[:2]
        if not 0 < width * height <= 8_400_000 or max(height, width) > 16384:
            raise ValidationError("Use an image within 8.4 million pixels and 16,384 per axis")
        image = image_value(source, (np.uint8, np.uint16, np.float32, np.float64), canonical=True)
        if image.dtype != np.uint8:
            image = convert_depth(image, "uint8")
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image[..., :3]
        mask = selection_mask(inputs, source)
        path = local_path(self, p["model_path"])
        raw, identity = model_bytes(path, bounded=True)
        if identity["sha256"] != p["model_sha256"].lower():
            raise ValidationError("SCRFD model SHA-256 differs", "model_sha256")
        settings = {key: int(p[key]) for key in ("input_width", "input_height", "threads")}
        settings.update(
            minimum_confidence=float(p["minimum_confidence"]),
            nms_threshold=float(p["nms_threshold"]),
        )
        report = _worker(np.ascontiguousarray(image), raw, settings, float(p["timeout_seconds"]))
        boxes, marks = report.pop("boxes"), report.pop("landmarks")
        scale = np.asarray(report["resized_size"], float) / (width, height)
        items, objects = [], []
        for slot, row in enumerate(boxes):
            native_coordinates, score = row[:4], float(row[4])
            raw_box = np.asarray(native_coordinates) / np.tile(scale, 2)
            x0, y0, x1, y1 = raw_box.tolist()
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if not (0 <= cx < width and 0 <= cy < height and contains(mask, (cx, cy))):
                continue
            x0, y0, x1, y1 = np.clip(raw_box, [0, 0, 0, 0], [width, height] * 2).tolist()
            w, h = x1 - x0, y1 - y0
            if min(w, h) <= 0:
                continue
            corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            points = []
            if marks is not None:
                xy = (np.asarray(marks[slot], float) + 0.5) / scale - 0.5
                points = [
                    {"name": name, "xy": [x, y], "in_image": 0 <= x < width and 0 <= y < height}
                    for name, (x, y) in zip(_POINTS, xy.tolist(), strict=True)
                ]
            items.append(
                {
                    "id": slot,
                    "class_id": 0,
                    "label": "face",
                    "score": score,
                    "orientation_measured": False,
                    "metrics": {
                        "x": x0,
                        "y": y0,
                        "width": w,
                        "height": h,
                        "area": w * h,
                        "center_x": (x0 + x1) / 2,
                        "center_y": (y0 + y1) / 2,
                        "aspect_ratio": w / h,
                        "score": score,
                        "angle": None,
                    },
                    "geometry": {
                        "bbox": [x0, y0, w, h],
                        "points": corners,
                        "unclipped_xyxy": raw_box.tolist(),
                        "network_xyxy": native_coordinates,
                        "landmarks": points,
                    },
                }
            )
            if self.generate_graphics:
                objects.append(graphic_object("polyline", corners, _COLOR, closed=True))
                objects.extend(
                    graphic_circle(*point["xy"], 2, _COLOR, filled=True)
                    for point in points
                    if point["in_image"]
                )
            if len(items) == p["maximum_faces"]:
                break

        preprocessing = {
            "network_size": report["network_size"],
            "resized_size": report["resized_size"],
            "scale_xy": scale.tolist(),
            "layout": "NCHW",
            "encoding": "RGB",
            "value_transform": "(uint8 - 127.5) / 128",
            "pad": "black, right and bottom",
        }
        report.update(
            model="insightface_scrfd_v1",
            backend="insightface",
            artifact=identity,
            settings=settings,
            preprocessing=preprocessing,
            preprocessing_revision=revision(preprocessing),
            candidate_limit_reached=report["native_count"] > len(boxes),
        )
        count = len(items)
        passed = count >= p["minimum_faces"]
        return Result(
            {
                "image": source,
                "collection": collection(
                    "boxes", items, source, self.input_payloads.get("image", {})
                ),
                "count": count,
                "report": report,
            },
            drawings={"SCRFD faces": GraphicDrawing(tuple(objects))} if objects else {},
            passed=passed,
            score=max((item["score"] for item in items), default=0.0),
            message=f"{count} face detections",
            fail_reasons=[] if passed else ["insightface.minimum_faces"],
        )
