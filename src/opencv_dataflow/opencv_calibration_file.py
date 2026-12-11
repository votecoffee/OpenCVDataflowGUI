"""Read native pinhole parameters and board poses from OpenCV FileStorage."""

import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from .calibration import validate_profile
from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .payloads import NO_VALUE

_MAX_BYTES = 2 * 1024 * 1024
_MAX_VIEWS = 64
_MAX_GRID_POINTS = 4096
_EXTENSIONS = {".yml", ".yaml", ".xml", ".json"}


def _count(node, name, maximum):
    if node.isInt() and 1 <= (value := int(node.real())) <= maximum:
        return value
    raise ValidationError(f"{name} must be a positive integer up to {maximum}")


def _scalar(node, name):
    if (node.isInt() or node.isReal()) and math.isfinite(value := node.real()):
        return value
    raise ValidationError(f"{name} must contain finite numbers")


def _values(node, name, size):
    if not node.isSeq() or node.size() != size:
        raise ValidationError(f"{name} needs {size} scalar values")
    return np.array([_scalar(node.at(i), name) for i in range(size)], dtype=np.float64)


def _matrix(node, name, limit, allow_point_channels=False):
    if not node.isMap():
        raise ValidationError(f"{name} must be an OpenCV matrix")
    rows = _count(node.getNode("rows"), f"{name} rows", limit)
    cols = _count(node.getNode("cols"), f"{name} columns", limit)
    depth = node.getNode("dt").string()
    channels = 3 if allow_point_channels and depth in ("3f", "3d") else 1
    size = rows * cols * channels
    if (depth not in ("f", "d") and channels != 3) or size > limit:
        raise ValidationError(f"{name} has unsupported depth or dimensions")
    shape = (rows, cols) if channels == 1 else (rows, cols, channels)
    return _values(node.getNode("data"), name, size).reshape(shape)


def _board(storage):
    width, height = storage.getNode("board_width"), storage.getNode("board_height")
    details = {}
    if not width.empty() or not height.empty():
        details["board_size"] = [
            _count(width, "board_width", _MAX_GRID_POINTS),
            _count(height, "board_height", _MAX_GRID_POINTS),
        ]
        if math.prod(details["board_size"]) > _MAX_GRID_POINTS:
            raise ValidationError(f"Board must have at most {_MAX_GRID_POINTS} points")
    step = storage.getNode("square_size")
    if not step.empty():
        details["square_size"] = _scalar(step, "square_size")
        if details["square_size"] <= 0:
            raise ValidationError("square_size must be positive")
    node = storage.getNode("grid_points")
    if not node.empty():
        limit = 3 * _MAX_GRID_POINTS
        if node.isSeq():
            size = node.size()
            if not 0 < size <= limit or size % 3:
                raise ValidationError("grid_points must contain bounded XYZ triples")
            points = _values(node, "grid_points", size).reshape(-1, 3)
        else:
            points = _matrix(node, "grid_points", limit, allow_point_channels=True)
            if points.shape[-1] != 3:
                raise ValidationError("grid_points matrix must store one XYZ triple per point")
            points = points.reshape(-1, 3)
        details["grid_points"] = points.tolist()
    return details


def _fit_report(storage, calibration):
    poses = storage.getNode("extrinsic_parameters")
    errors = storage.getNode("per_view_reprojection_errors")
    if poses.empty() and errors.empty():
        return NO_VALUE
    rows = _matrix(poses, "extrinsic_parameters", _MAX_VIEWS * 6)
    errors = _matrix(errors, "per_view_reprojection_errors", _MAX_VIEWS)
    count = len(rows)
    if rows.shape[1] != 6 or errors.size != count or 1 not in errors.shape or np.any(errors < 0):
        raise ValidationError("Expected one rotation/translation row and nonnegative RMS per view")
    reported_count = storage.getNode("nframes")
    if not reported_count.empty() and _count(reported_count, "nframes", _MAX_VIEWS) != count:
        raise ValidationError("nframes differs from the number of extrinsic rows")
    rms = errors.reshape(-1)
    worst = int(np.argmax(rms))
    return {
        "model": "pinhole_fit_report_v1",
        "rms_pixels": calibration["rms_pixels"],
        "worst_view_index": worst,
        "worst_view_rms_pixels": float(rms[worst]),
        "translation_units": calibration["units"],
        "pose_direction": "board_to_camera",
        "views": [
            {
                "view_index": index,
                "image_name": None,
                "rms_pixels": float(error),
                "rotation_vector_radians": row[:3].tolist(),
                "translation_vector": row[3:].tolist(),
            }
            for index, (row, error) in enumerate(zip(rows, rms, strict=True))
        ],
    }


def read_calibration(data, units):
    if not 0 < len(data) <= _MAX_BYTES:
        raise ValidationError("Calibration file must contain 1 byte to 2 MiB")
    try:
        storage = cv2.FileStorage(
            data.decode("utf-8-sig"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY
        )
        try:
            if not storage.isOpened():
                raise ValidationError("Unable to open OpenCV FileStorage")
            camera = _matrix(storage.getNode("camera_matrix"), "camera_matrix", 9)
            distortion = _matrix(
                storage.getNode("distortion_coefficients"), "distortion_coefficients", 14
            )
            if 1 not in distortion.shape:
                raise ValidationError("distortion_coefficients must be a row or column vector")
            calibration = {
                "model": "opencv_pinhole_v1",
                "camera_matrix": camera.tolist(),
                "distortion": distortion.reshape(-1).tolist(),
                "image_size": [
                    _count(storage.getNode(key), key, 2**31 - 1)
                    for key in ("image_width", "image_height")
                ],
                "rms_pixels": _scalar(storage.getNode("avg_reprojection_error"), "avg_reprojection_error"),
                "units": units,
            }
            validate_profile(calibration)
            report = _fit_report(storage, calibration)
            calibration["views"] = 0 if report is NO_VALUE else len(report["views"])
            return calibration, report, _board(storage)
        finally:
            storage.release()
    except (cv2.error, SystemError, UnicodeError) as exc:
        raise ValidationError("Unable to read OpenCV FileStorage calibration") from exc


class LoadOpenCVCalibration(Block):
    type_id, title = "input.opencv_calibration", "Load OpenCV pinhole calibration"
    category, block_type, subtype = "Input", "Input", "Calibration profiles"
    description = "Import pinhole intrinsics and any stored board-to-camera poses from OpenCV FileStorage."
    outputs = (Port("calibration", "data"), Port("fit_report", "data", required=False), Port("info", "data"))
    defaults = {"path": "", "path_base": "project", "units": "unitless"}
    parameter_choices = {"path_base": ("project", "working_directory"), "units": ("unitless", "mm", "m")}
    parameter_help = {
        "path": "OpenCV pinhole FileStorage in YAML, XML or JSON. Save extrinsics in OpenCV to view poses.",
        "path_base": "Resolve a relative path from the project folder or process working directory.",
        "units": "Units used for the original target dimensions. Applies without rescaling.",
    }
    output_help = {
        "calibration": "Pinhole intrinsics, distortion, image size and aggregate RMS.",
        "fit_report": "Board-to-camera rotations in radians, translations and view RMS. Available with extrinsics.",
        "info": "File identity and optional target grid, square size and XYZ points.",
    }
    parallel_safe = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        value = p["path"]
        if not isinstance(value, str) or not value.strip() or Path(value).suffix.lower() not in _EXTENSIONS:
            raise ValidationError("Select an OpenCV YAML, XML or JSON calibration file", "path")

    def process(self, inputs):
        p = self.parameters
        path = Path(p["path"])
        if p["path_base"] == "project" and not path.is_absolute():
            if self.project_dir is None:
                raise ValidationError("Save or open the project to use a relative calibration path", "path")
            path = self.project_dir / path
        if not path.is_file():
            raise ValidationError("Calibration path must name an existing file", "path")
        with path.open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
        calibration, report, board = read_calibration(data, p["units"])
        digest = hashlib.sha256(data).hexdigest()
        calibration["source_file_sha256"] = digest
        if report is not NO_VALUE:
            report["source_file_sha256"] = digest
        info = {
            "filename": path.name, "sha256": digest,
            "view_count": calibration["views"], **board,
        }
        return Result(
            {"calibration": calibration, "fit_report": report, "info": info},
            message=f"Loaded pinhole calibration · {calibration['views']} fitted poses",
        )
