"""Read and write native pinhole parameters and board poses with OpenCV FileStorage."""

import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from .calibration import validate_profile
from .calibration_pose_scene import _fit_views
from .core import Block, Port, Result
from .geometry_fileio import exclusive_output
from .parameter_validation import ValidationError
from .payloads import NO_VALUE

_MAX_BYTES = 2 * 1024 * 1024
_MAX_VIEWS = 64
_MAX_GRID_POINTS = 4096
_EXTENSIONS = {".yml", ".yaml", ".xml", ".json"}
_FORMATS = {"yaml": ".yml", "xml": ".xml", "json": ".json"}
_UNITS = ("unitless", "mm", "m")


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
    data = node.getNode("data")
    # The native XML writer stores a one-element matrix as a scalar.
    if size == 1 and not data.isSeq():
        return np.array([[_scalar(data, name)]], dtype=np.float64)
    return _values(data, name, size).reshape(shape)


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
            if units == "from_file":
                units = storage.getNode("dataflow_target_units").string()
                if units not in _UNITS:
                    raise ValidationError("File needs embedded Dataflow target units")
            calibration = {
                "model": "opencv_pinhole_v1",
                "camera_matrix": camera.tolist(),
                "distortion": distortion.reshape(-1).tolist(),
                "image_size": [
                    _count(storage.getNode(key), key, 2**31 - 1)
                    for key in ("image_width", "image_height")
                ],
                "rms_pixels": _scalar(
                    storage.getNode("avg_reprojection_error"), "avg_reprojection_error",
                ),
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


def _profile_fields(calibration):
    if not isinstance(calibration, dict) or calibration.get("model") != "opencv_pinhole_v1":
        raise ValidationError("Connect an OpenCV pinhole calibration")
    if calibration.get("units") not in _UNITS:
        raise ValidationError("Calibration target units must be mm, m or unitless")
    validate_profile(calibration)
    width, height = calibration["image_size"]
    if any(type(size) is not int or size >= 2**31 for size in (width, height)):
        raise ValidationError("Calibration image dimensions exceed the FileStorage integer range")
    return {
        "image_width": width, "image_height": height,
        "camera_matrix": np.asarray(calibration["camera_matrix"], np.float64),
        "distortion_coefficients": np.asarray(calibration["distortion"], np.float64).reshape(1, -1),
        "avg_reprojection_error": float(calibration["rms_pixels"]),
        "dataflow_target_units": calibration["units"],
    }


def _view_fields(calibration, fit_report):
    rows, errors = [], []
    for index, view in enumerate(_fit_views(calibration, fit_report)):
        if not isinstance(view, dict) or view.get("view_index") != index:
            raise ValidationError("Fit report views must be indexed in their original order")
        rotation = np.asarray(view.get("rotation_vector_radians"), np.float64)
        translation = np.asarray(view.get("translation_vector"), np.float64)
        if rotation.shape != (3,) or translation.shape != (3,):
            raise ValidationError("Each view needs one rotation and translation triple")
        rows.append(np.concatenate((rotation, translation)))
        errors.append(float(view.get("rms_pixels", math.nan)))
    rows, errors = np.asarray(rows), np.asarray(errors)
    if not np.isfinite(rows).all() or not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValidationError("Fit report must contain finite poses and nonnegative RMS errors")
    return {
        "nframes": len(rows), "extrinsic_parameters": rows,
        "per_view_reprojection_errors": errors.reshape(-1, 1),
    }


def _board_fields(calibration, board):
    if not isinstance(board, dict):
        raise ValidationError("Board details must be a record")
    if board.get("sha256") is not None and board["sha256"] != calibration.get("source_file_sha256"):
        raise ValidationError("Board details and profile must come from the same calibration file")
    fields = {}
    if "board_size" in board:
        size = board["board_size"]
        if (
            not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(value) is not int or value <= 0 for value in size)
            or math.prod(size) > _MAX_GRID_POINTS
        ):
            raise ValidationError(f"Board size requires 1–{_MAX_GRID_POINTS} total grid points")
        fields.update(board_width=size[0], board_height=size[1])
    if "square_size" in board:
        square = float(board["square_size"])
        if not math.isfinite(square) or square <= 0:
            raise ValidationError("square_size must be finite and positive")
        fields["square_size"] = square
    if "grid_points" in board:
        raw = board["grid_points"]
        if not isinstance(raw, (tuple, list)) or not 1 <= len(raw) <= _MAX_GRID_POINTS:
            raise ValidationError(f"Grid must contain 1–{_MAX_GRID_POINTS} XYZ triples")
        points = np.asarray(raw, np.float64)
        if points.shape != (len(raw), 3) or not np.isfinite(points).all():
            raise ValidationError("Grid points must be finite XYZ triples")
        fields["grid_points"] = points
    return fields


def encode_calibration(calibration, extension, *, fit_report=None, board=None):
    """Serialize a portable pinhole record with native OpenCV field names."""
    if extension not in _EXTENSIONS:
        raise ValidationError("Use YAML, XML or JSON for an OpenCV pinhole profile")
    fields = _profile_fields(calibration)
    if fit_report is not None:
        fields.update(_view_fields(calibration, fit_report))
    if board is not None:
        fields.update(_board_fields(calibration, board))
    storage = cv2.FileStorage(
        "calibration" + extension, cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY
    )
    try:
        if not storage.isOpened():
            raise ValidationError("Unable to encode OpenCV FileStorage calibration")
        for name, value in fields.items():
            storage.write(name, value)
        data = storage.releaseAndGetString()
    finally:
        storage.release()
    if not 0 < len(data.encode("utf-8")) <= _MAX_BYTES:
        raise ValidationError("Encoded calibration must contain 1 byte to 2 MiB")
    return data


def _resolve_path(block, value):
    path = Path(value)
    if block.parameters["path_base"] == "project" and not path.is_absolute():
        if block.project_dir is None:
            raise ValidationError("Save or open the project to resolve a relative path", "path")
        path = block.project_dir / path
    return path


class LoadOpenCVCalibration(Block):
    type_id, title = "input.opencv_calibration", "Load OpenCV pinhole calibration"
    category, block_type, subtype = "Input", "Input", "Calibration profiles"
    description = "Import pinhole intrinsics and board-to-camera poses from OpenCV FileStorage."
    inputs = (Port("storage", "text", required=False, required_when_connected=True),)
    outputs = (
        Port("calibration", "data"),
        Port("fit_report", "data", required=False),
        Port("info", "data"),
    )
    defaults = {"source": "file", "path": "", "path_base": "project", "units": "unitless"}
    parameter_choices = {
        "source": ("file", "storage"),
        "path_base": ("project", "working_directory"),
        "units": (*_UNITS, "from_file"),
    }
    parameter_help = {
        "source": "Read a file or a wired block's in-memory FileStorage text.",
        "path": "OpenCV YAML, XML or JSON calibration path in File mode.",
        "path_base": "Resolve relative paths from the project folder or working directory.",
        "units": "Declare target units or read embedded units. Values keep their scale.",
    }
    input_help = {"storage": "OpenCV FileStorage text for Storage mode."}
    output_help = {
        "calibration": "Pinhole intrinsics, distortion, image size and aggregate RMS.",
        "fit_report": "Board-to-camera rotations in radians, translations and view RMS.",
        "info": "File identity and optional target grid, square size and XYZ points.",
    }
    parallel_safe = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        value = p["path"]
        if p["source"] == "file" and (
            not isinstance(value, str) or not value.strip()
            or Path(value).suffix.lower() not in _EXTENSIONS
        ):
            raise ValidationError("Select an OpenCV YAML, XML or JSON calibration file", "path")

    def process(self, inputs):
        p = self.parameters
        filename = None
        if p["source"] == "storage":
            text = inputs.get("storage")
            if not isinstance(text, str) or not 0 < len(text) <= _MAX_BYTES:
                raise ValidationError("Connect FileStorage text up to 2 MiB")
            data = text.encode("utf-8")
        else:
            path = _resolve_path(self, p["path"])
            if not path.is_file():
                raise ValidationError("Calibration path must name an existing file", "path")
            with path.open("rb") as stream:
                data = stream.read(_MAX_BYTES + 1)
            filename = path.name
        calibration, report, board = read_calibration(data, p["units"])
        digest = hashlib.sha256(data).hexdigest()
        calibration["source_file_sha256"] = digest
        if report is not NO_VALUE:
            report["source_file_sha256"] = digest
        info = {
            "filename": filename, "sha256": digest,
            "view_count": calibration["views"], **board,
        }
        return Result(
            {"calibration": calibration, "fit_report": report, "info": info},
            message=f"Loaded pinhole calibration · {calibration['views']} fitted poses",
        )


class SaveOpenCVCalibration(Block):
    type_id, title = "output.opencv_calibration", "Save OpenCV pinhole calibration"
    category, block_type, subtype = "Output", "Output", "Calibration profiles"
    inputs = (
        Port("calibration", "data"),
        Port("fit_report", "data", required=False, required_when_connected=True),
        Port("board", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("storage", "text"), Port("info", "data"))
    defaults = {"format": "yaml", "path": "", "path_base": "project"}
    parameter_choices = {"format": tuple(_FORMATS), "path_base": ("project", "working_directory")}
    parameter_help = {
        "format": "Text encoding with a blank path. A file uses its extension.",
        "path": "Optional new YAML, XML or JSON path. A blank path emits text only.",
        "path_base": "Resolve relative paths from the project folder or working directory.",
    }
    input_help = {
        "calibration": "Fitted or imported pinhole intrinsics with their target units.",
        "fit_report": "Optional pose vectors and RMS values from the same fit.",
        "board": "Board dimensions, spacing and XYZ points from the loader’s Info record.",
    }
    output_help = {
        "storage": "OpenCV FileStorage text. Wire to the loader in Storage mode to reopen it.",
        "info": "SHA-256, optional filename, target units and number of exported poses.",
    }
    preview_safe = False

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        path = p["path"]
        if not isinstance(path, str) or (path and Path(path).suffix.lower() not in _EXTENSIONS):
            raise ValidationError("Use a new YAML, XML or JSON path, or leave it blank", "path")

    def process(self, inputs):
        value = self.parameters["path"]
        path = _resolve_path(self, value) if value else None
        extension = path.suffix.lower() if path else _FORMATS[self.parameters["format"]]
        text = encode_calibration(
            inputs["calibration"], extension,
            fit_report=inputs.get("fit_report"), board=inputs.get("board"),
        )
        data = text.encode("utf-8")
        restored, _, _ = read_calibration(data, "from_file")
        if path is not None:
            with exclusive_output(
                path, ".calibration-", _MAX_BYTES, "File exceeds 2 MiB",
            ) as stream:
                stream.write(data)
        info = {
            "filename": path.name if path else None,
            "sha256": hashlib.sha256(data).hexdigest(),
            "view_count": restored["views"],
            "units": restored["units"],
        }
        return Result(
            {"storage": text, "info": info}, message=f"Encoded {restored['views']} fitted poses",
        )
