"""Import and export the bounded OpenCV ColorCorrectionModel FileStorage record."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from .color_calibration import LINEARIZATION, MATRICES, load_ccm, validated_ccm
from .core import Block, Port, Result
from .parameter_validation import ValidationError


MAX_BYTES = 16_384
EXTENSIONS = {".yml", ".yaml", ".xml", ".json"}


def node_number(node, *, integer=False):
    if node.isInt():
        return int(node.real())
    if not integer and node.isReal():
        return node.real()
    raise ValidationError("Color correction profile contains a missing or invalid number")


def numbers(node, count):
    if not node.isSeq() or node.size() != count:
        raise ValidationError(f"Color correction profile needs a sequence of {count} numbers")
    return [node_number(node.at(i)) for i in range(count)]


def matrix_record(node, rows, cols):
    if not node.isMap():
        raise ValidationError("Color correction profile is missing an OpenCV matrix")
    size = (node_number(node.getNode("rows"), integer=True),
            node_number(node.getNode("cols"), integer=True))
    if size != (rows, cols) or node.getNode("dt").string() != "d":
        raise ValidationError("Color correction profile has unsupported matrix dimensions or depth")
    return {"type_id": "opencv-matrix", "rows": rows, "cols": cols, "dt": "d",
            "data": numbers(node.getNode("data"), rows * cols)}


def read_profile(data):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValidationError("Color correction profile must contain 1..16384 bytes")
    storage = cv2.FileStorage(
        data.decode("utf-8-sig"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY
    )
    try:
        root = storage.getNode("ColorCorrectionModel")
        if not root.isMap():
            raise ValidationError("Profile needs the OpenCV ColorCorrectionModel root")
        native = {
            key: node_number(root.getNode(key), integer=True)
            for key in ("csEnum", "ccm_type", "distance", "linear_type", "deg")
        }
        rows = {MATRICES["linear"]: 3, MATRICES["affine"]: 4}.get(native["ccm_type"])
        if rows is None or not 1 <= native["deg"] <= 8:
            raise ValidationError("Unsupported color correction matrix type or polynomial degree")
        native["ccm"] = matrix_record(root.getNode("ccm"), rows, 3)
        native.update(loss=node_number(root.getNode("loss")), gamma=node_number(root.getNode("gamma")))
        threshold = root.getNode("saturated_threshold")
        if not threshold.empty():
            native["saturated_threshold"] = numbers(threshold, 2)
        native["linear"] = {}
        linear = root.getNode("linear")
        if native["linear_type"] == LINEARIZATION["gamma"]:
            native["linear"]["gamma"] = node_number(linear.getNode("gamma"))
        elif native["linear_type"] == LINEARIZATION["color_polynomial"]:
            degree = node_number(linear.getNode("deg"), integer=True)
            if degree != native["deg"]:
                raise ValidationError("Color correction polynomial degree differs from the model")
            native["linear"]["deg"] = degree
            for channel in ("pr", "pg", "pb"):
                polynomial = linear.getNode(channel)
                if node_number(polynomial.getNode("deg"), integer=True) != degree:
                    raise ValidationError("Color correction channel polynomial has the wrong degree")
                native["linear"][channel] = {
                    "deg": degree,
                    "p": matrix_record(polynomial.getNode("p"), degree + 1, 1),
                }
    finally:
        storage.release()
    safe = validated_ccm({"model": "color_correction_v1", "opencv": native})
    return {"model": "color_correction_v1", "opencv": safe}


class _ProfileFile(Block):
    defaults = {"path": "", "path_base": "project"}
    parameter_choices = {"path_base": ("project", "working_directory")}
    parameter_help = {"path": "OpenCV ColorCorrectionModel FileStorage (.yml, .yaml, .xml or .json)."}
    process_inputs_readonly = True

    def path(self):
        value = self.parameters["path"]
        if not isinstance(value, str) or not value.strip():
            raise ValidationError("Choose a color correction profile path", "path")
        path = Path(value)
        if path.suffix.lower() not in EXTENSIONS:
            raise ValidationError("Use a YAML, XML or JSON profile extension", "path")
        if not path.is_absolute() and self.parameters["path_base"] == "project":
            if self.project_dir is None:
                raise ValidationError("Save or open the project before using a relative profile path")
            path = self.project_dir / path
        return path

    @staticmethod
    def info(path, data):
        return {"filename": path.name, "file_sha256": hashlib.sha256(data).hexdigest()}


class LoadColorCorrection(_ProfileFile):
    type_id, title = "input.color_correction_model", "Load color correction model"
    category, block_type, subtype = "Input", "Input", "Calibration profiles"
    outputs = (Port("model", "data"), Port("info", "data"))
    parallel_safe = True

    def process(self, inputs):
        path = self.path()
        with path.open("rb") as file:
            data = file.read(MAX_BYTES + 1)
        return Result(
            {"model": read_profile(data), "info": self.info(path, data)},
            message=f"Loaded color correction profile {path.name}",
        )


class SaveColorCorrection(_ProfileFile):
    type_id, title = "output.color_correction_model", "Save color correction model"
    category, block_type, subtype = "Output", "Output", "Calibration profiles"
    defaults = {**_ProfileFile.defaults, "path": "ccm_output.yml"}
    inputs, outputs = (Port("model", "data"),), (Port("info", "data"),)
    preview_safe = False

    def process(self, inputs):
        path = self.path()
        if path.exists():
            raise FileExistsError("Choose a new path; existing color profiles are preserved")
        model = load_ccm(inputs["model"])
        storage = cv2.FileStorage(
            "ccm" + path.suffix.lower(), cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY
        )
        try:
            model.write(storage)
            data = storage.releaseAndGetString().encode("utf-8")
        finally:
            storage.release()
        read_profile(data)
        staged = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                staged = Path(stream.name)
                stream.write(data)
            os.link(staged, path)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        return Result({"info": self.info(path, data)}, message=f"Saved color correction profile {path.name}")
