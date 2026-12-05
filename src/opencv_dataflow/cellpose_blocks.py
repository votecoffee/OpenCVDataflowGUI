"""Source-grid Cellpose-SAM labels and diagnostics for microscopy graphs."""

import json
import math
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .cellpose_worker import MAX_WEIGHTS
from .core import Block, Port, Result
from .external_python import isolated_python
from .graphics_layers import GraphicDrawing, graphic_box
from .images import ImageArray
from .label_measurement import MAX_LABEL_PIXELS, measure_regions
from .ml_common import local_path
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .processing import gray_image, image_value
from .selection import selection_mask

RUNTIME_ENV = "OPENCV_DATAFLOW_CELLPOSE_PYTHON"
_DEPTHS = (np.uint8, np.uint16, np.float32)
_COLORS = ("red", "green", "blue")


def _interpreter():
    return isolated_python(RUNTIME_ENV, "cellpose-cpu", "Cellpose")


def _worker(image, settings, timeout):
    executable = _interpreter()
    script = Path(__file__).with_name("cellpose_worker.py").resolve()
    with TemporaryDirectory(prefix="opencv-dataflow-cellpose-") as directory:
        root = Path(directory)
        np.save(root / "image.npy", image, allow_pickle=False)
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
            raise ValidationError("Cellpose worker timed out", "timeout_seconds") from exc
        if run.returncode:
            detail = run.stderr.decode("utf-8", errors="replace").strip()[-1200:]
            raise ValidationError(f"Cellpose worker exited with code {run.returncode}. {detail}")
        labels = np.load(root / "labels.npy", allow_pickle=False)
        flow, score = NO_VALUE, NO_VALUE
        if settings["emit_diagnostics"]:
            flow = ImageArray(np.load(root / "flow.npy", allow_pickle=False), "rgb")
            score = ImageArray(np.load(root / "score.npy", allow_pickle=False), "gray")
        return labels, flow, score, json.loads((root / "response.json").read_text("utf-8"))


def _model_image(source, channel):
    if channel == "gray":
        return gray_image(source, _DEPTHS)
    image = image_value(source, _DEPTHS, canonical=True)
    if channel in _COLORS:
        if image.ndim != 3:
            raise ValidationError("Select gray or auto for a monochrome image", "channel")
        return image[..., 2 - _COLORS.index(channel)]
    return image if image.ndim == 2 else image[..., 2::-1]


def _select_labels(labels, mask, fraction):
    pixels = labels.ravel()
    count_by_id = np.bincount(pixels)
    count_by_id[0] = 0
    before = int(np.count_nonzero(count_by_id))
    if mask is not None:
        selected = np.bincount(pixels[mask.ravel() != 0], minlength=len(count_by_id))
        keep = (count_by_id > 0) & (selected > 0) & (selected >= fraction * count_by_id)
        labels = np.where(keep[labels], labels, 0)
        count_by_id[~keep] = 0
    return labels, count_by_id, before


class CellposeSegment(Block):
    type_id, title = "ml.cellpose_segment", "Cellpose-SAM instance segmentation"
    category, block_type, subtype = "ML", "ML", "Segmentation"
    description = "Run local Cellpose-SAM on a 2D image and emit a source-grid label plane."
    payload_reference = "image"
    requires_serial_execution = process_inputs_readonly = True
    preview_safe = False
    project_asset_parameters = (*Block.project_asset_parameters, "model_path")
    project_path_parameters = ("model_path",)
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("labels"),
        Port("mask", visual_type="region"),
        Port("count", "integer"),
        Port("report", "data"),
        Port("flow_color", required=False),
        Port("cell_score", required=False),
    )
    defaults = {
        "model_path": "",
        "model_sha256": "",
        "channel": "auto",
        "normalization": "percentile",
        "normalize_low": 1.0,
        "normalize_high": 99.0,
        "diameter": 0.0,
        "flow_threshold": 0.4,
        "cell_score_threshold": 0.0,
        "min_size": 15,
        "max_size_fraction": 0.4,
        "iterations": 0,
        "tile_overlap": 0.1,
        "batch_size": 1,
        "threads": 4,
        "precision": "float32",
        "timeout_seconds": 240.0,
        "minimum_overlap": 0.5,
        "minimum_instances": 1,
        "preview_count": 64,
        "emit_diagnostics": False,
    }
    parameter_choices = {
        "channel": ("auto", "gray", *_COLORS),
        "normalization": ("percentile", "normalized_input"),
        "precision": ("float32", "bfloat16"),
    }
    parameter_ranges = {
        "normalize_low": NumericRange(0, 100),
        "normalize_high": NumericRange(0, 100),
        "diameter": NumericRange(0, 2048),
        "flow_threshold": NumericRange(0, 5),
        "cell_score_threshold": NumericRange(-20, 20),
        "min_size": NumericRange(1, 10000, whole=True),
        "max_size_fraction": NumericRange(0.001, 1),
        "iterations": NumericRange(0, 1000, whole=True),
        "tile_overlap": NumericRange(0.05, 0.5),
        "batch_size": NumericRange(1, 4, whole=True),
        "threads": NumericRange(1, 16, whole=True),
        "timeout_seconds": NumericRange(1, 900),
        "minimum_overlap": NumericRange(0, 1),
        "minimum_instances": NumericRange(0, 10000, whole=True),
        "preview_count": NumericRange(0, 250, whole=True),
    }
    parameter_help = {
        "model_path": "Local Cellpose-SAM ViT-L weights. The worker verifies a copy.",
        "model_sha256": "Expected SHA-256 of the weight file.",
        "channel": "Use supplied grayscale/RGB, convert to gray, or select a named color channel.",
        "normalization": "Use channel percentiles or supply samples normalized to [0, 1].",
        "diameter": "Expected object diameter in pixels. Zero keeps the supplied image scale.",
        "flow_threshold": "Maximum flow consistency error. Zero disables this filter.",
        "cell_score_threshold": "Native foreground score threshold before instance reconstruction.",
        "min_size": "Minimum instance area in source pixels.",
        "max_size_fraction": "Maximum instance area as a fraction of the full image.",
        "iterations": "Dynamics iterations. Zero lets Cellpose choose based on image scaling.",
        "tile_overlap": "Overlap between native 256-pixel tiles.",
        "batch_size": "Number of inference tiles per CPU batch.",
        "threads": "PyTorch CPU threads for this worker.",
        "timeout_seconds": "Worker time limit for model snapshot, load and inference.",
        "minimum_overlap": "Fraction of an instance that must overlap the wired selection.",
        "minimum_instances": "Minimum retained instance count to pass.",
        "preview_count": "Maximum number of instance boxes drawn on the original image.",
        "emit_diagnostics": "Transfer native RGB flow colors and raw foreground scores.",
    }
    input_help = {
        "image": "A 2D grayscale or color uint8, uint16 or float32 image.",
        "mask": "Keep whole instances that overlap this mask by the configured fraction.",
        "region": "Intersect this region with any wired mask before filtering instances.",
    }
    output_help = {
        "labels": "Source-grid int32 labels with zero background and retained native IDs.",
        "mask": "255 at pixels in a retained instance.",
        "flow_color": "Optional native RGB flow diagnostic for the unfiltered inference.",
        "cell_score": "Optional float32 native foreground score before instance filtering.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["model_path"], str) or not p["model_path"].strip():
            raise ValidationError("Choose a local Cellpose-SAM weight file", "model_path")
        if not isinstance(p["model_sha256"], str) or not re.fullmatch(
            r"[a-fA-F0-9]{64}", p["model_sha256"]
        ):
            raise ValidationError("Enter the model's 64-digit SHA-256", "model_sha256")
        if p["normalize_low"] >= p["normalize_high"]:
            raise ValidationError("Low percentile must be below high percentile", "normalize_low")
        if 0 < p["diameter"] < 5:
            raise ValidationError("Use zero or a diameter of at least five pixels", "diameter")
        if type(p["emit_diagnostics"]) is not bool:
            raise ValidationError("Choose an on or off value", "emit_diagnostics")

    def process(self, inputs):
        p, source = self.parameters, inputs["image"]
        height, width = source.shape[:2]
        scale = 30 / p["diameter"] if p["diameter"] else 1
        working_size = [math.ceil(width * scale), math.ceil(height * scale)]
        if (
            min(height, width, *working_size) < 8
            or max(height, width, *working_size) > 2048
            or max(height * width, math.prod(working_size)) > MAX_LABEL_PIXELS
        ):
            raise ValidationError("Cellpose source and working axes must fit 8..2048 pixels")
        image = _model_image(source, p["channel"])
        if p["normalization"] == "normalized_input" and (image.min() < 0 or image.max() > 1):
            raise ValidationError("Normalized input samples must be in [0, 1]", "normalization")
        scope = selection_mask(inputs, source)
        path = local_path(self, p["model_path"])
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_WEIGHTS:
            raise ValidationError("Choose a local Cellpose weight file up to 2 GiB", "model_path")
        settings = {key: int(p[key]) for key in ("min_size", "iterations", "batch_size", "threads")}
        settings.update(
            {
                key: p[key]
                for key in (
                    "diameter",
                    "cell_score_threshold",
                    "flow_threshold",
                    "max_size_fraction",
                    "tile_overlap",
                    "normalization",
                    "precision",
                    "emit_diagnostics",
                )
            }
        )
        settings["percentiles"] = [p["normalize_low"], p["normalize_high"]]
        labels, flow, score, report = _worker(
            np.ascontiguousarray(image),
            {**settings, "model_path": str(path), "model_sha256": p["model_sha256"].lower()},
            float(p["timeout_seconds"]),
        )
        labels, counts, before = _select_labels(labels, scope, float(p["minimum_overlap"]))
        count = int(np.count_nonzero(counts))
        report.update(
            model="cellpose_instances_v1",
            settings=settings,
            channel=p["channel"],
            source_size=[width, height],
            native_count=before,
            retained_count=count,
            minimum_overlap=p["minimum_overlap"] if scope is not None else None,
        )
        drawings = {}
        if self.generate_graphics and count and p["preview_count"]:
            limit = int(p["preview_count"])
            largest = np.flatnonzero(counts)
            largest = largest[np.argsort(-counts[largest], kind="stable")[:limit]]
            visible = np.zeros(len(counts), dtype=bool)
            visible[largest] = True
            instances = measure_regions(labels, visible[labels], None)
            drawings["Cellpose instances"] = GraphicDrawing(
                tuple(
                    graphic_box(*item["geometry"]["bounds"], (60, 230, 120)) for item in instances
                )
            )
        passed = count >= p["minimum_instances"]
        return Result(
            {
                "labels": ImageArray(labels, "gray"),
                "mask": ImageArray((labels > 0).astype(np.uint8) * 255, "gray"),
                "count": count,
                "report": report,
                "flow_color": flow,
                "cell_score": score,
            },
            passed=passed,
            message=f"{count} labeled instances",
            fail_reasons=[] if passed else ["cellpose.minimum_instances"],
            drawings=drawings,
        )
