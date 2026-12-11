"""Versioned, grid-bound JSON for replaying and composing medical transforms."""

import hashlib
import json
import math
import os
from pathlib import Path
from sys import float_info
from tempfile import NamedTemporaryFile

import numpy as np

from .calibration_revisions import check_sha256, digest
from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .payloads import NO_VALUE
from .simpleitk_affine import medical_affine, medical_affine_transform
from .simpleitk_image import (
    META_MODEL,
    geometry,
    set_information,
    validate_metadata,
)

TRANSFORM_MODEL = "simpleitk_transform_v1"
SPLINE_MODEL = "simpleitk_bspline_transform_v1"
COMPOSITE_MODEL = "simpleitk_composite_transform_v1"
MAX_SPLINE_COEFFICIENTS = 4096
MAX_TRANSFORM_BYTES = 2 * 1024 * 1024
_MAX_STAGES = 8
_MODEL_FIELDS = {TRANSFORM_MODEL: "matrix", SPLINE_MODEL: "spline", COMPOSITE_MODEL: "stages"}
_COMMON_FIELDS = {
    "model",
    "direction",
    "fixed_grid",
    "moving_grid",
    "fit",
    "resampling",
    "revision",
}
_GRID_FIELDS = {"dimension", "size_xyz", "origin_xyz", "spacing_xyz", "direction_xyz"}


def transform_record(matrix, fixed_grid, moving_grid, fit, resampling):
    return _record(TRANSFORM_MODEL, matrix, fixed_grid, moving_grid, fit, resampling)


def spline_transform_record(spline, fixed_grid, moving_grid, fit, resampling):
    return _record(SPLINE_MODEL, spline, fixed_grid, moving_grid, fit, resampling)


def _record(model, value, fixed_grid, moving_grid, fit, resampling):
    record = {
        "model": model,
        "direction": "fixed_to_moving",
        _MODEL_FIELDS[model]: value,
        "fixed_grid": fixed_grid,
        "moving_grid": moving_grid,
        "fit": fit,
        "resampling": resampling,
    }
    record["revision"] = digest(record)
    return record


def _grid_dimension(grid):
    if not isinstance(grid, dict) or grid.keys() != _GRID_FIELDS:
        raise ValidationError("Medical transform needs complete grid geometry")
    validate_metadata({"model": META_MODEL, **grid})
    return grid["dimension"]


def _finite_number(value):
    return type(value) in (float, int) and -float_info.max <= value <= float_info.max


def _validate_spline(spline, dimension):
    if not isinstance(spline, dict) or spline.keys() != {"order", "grid", "coefficients"}:
        raise ValidationError("Invalid medical B-spline lattice")
    grid = spline["grid"]
    order = spline["order"]
    if (
        _grid_dimension(grid) != dimension
        or type(order) is not int
        or order not in (1, 2, 3)
        or min(grid["size_xyz"]) <= order
    ):
        raise ValidationError("Medical B-spline lattice must match grid dimension and order")
    count = dimension * math.prod(grid["size_xyz"])
    coefficients = spline["coefficients"]
    if (
        count > MAX_SPLINE_COEFFICIENTS
        or not isinstance(coefficients, list)
        or len(coefficients) != count
        or not all(map(_finite_number, coefficients))
    ):
        raise ValidationError("Medical B-spline needs the expected finite, bounded coefficients")


def _check_stage_links(stages):
    for first, second in zip(stages, stages[1:]):
        if first["moving_grid"] != second["fixed_grid"]:
            raise ValidationError("Medical transform stages have different intermediate grids")


def _validate_chain(record):
    stages = record["stages"]
    if not isinstance(stages, list) or not 2 <= len(stages) <= _MAX_STAGES:
        raise ValidationError(f"Medical composite must contain 2 to {_MAX_STAGES} stages")
    for stage in stages:
        _read_record(stage, allow_chain=False)
    _check_stage_links(stages)
    if (
        record["fixed_grid"] != stages[0]["fixed_grid"]
        or record["moving_grid"] != stages[-1]["moving_grid"]
        or record["resampling"] != stages[-1]["resampling"]
    ):
        raise ValidationError(
            "Medical composite endpoints or intensity settings differ from stages"
        )


def _read_record(record, *, allow_chain):
    model = record.get("model") if isinstance(record, dict) else None
    model_field = _MODEL_FIELDS.get(model) if isinstance(model, str) else None
    if (
        model_field is None
        or record.keys() != _COMMON_FIELDS | {model_field}
        or record["direction"] != "fixed_to_moving"
        or (model == COMPOSITE_MODEL and not allow_chain)
    ):
        raise ValidationError("Expected a fixed-to-moving SimpleITK transform record")
    dimension = _grid_dimension(record["fixed_grid"])
    if _grid_dimension(record["moving_grid"]) != dimension:
        raise ValidationError("Medical transform needs matching fixed and moving dimensions")
    matrix = None
    if model == TRANSFORM_MODEL:
        matrix = medical_affine(record["matrix"], "matrix")
        if matrix is None or matrix.shape != (dimension + 1, dimension + 1):
            raise ValidationError("Medical transform matrix must match both grid dimensions")
    elif model == SPLINE_MODEL:
        _validate_spline(record["spline"], dimension)
    else:
        _validate_chain(record)
    fit = record["fit"]
    if (
        not isinstance(fit, dict)
        or fit.keys() != {"block_type", "backend", "backend_version", "settings", "diagnostics"}
        or any(
            type(fit[key]) is not str or not 1 <= len(fit[key]) <= 80
            for key in ("block_type", "backend", "backend_version")
        )
        or not isinstance(fit["settings"], dict)
        or not isinstance(fit["diagnostics"], dict)
    ):
        raise ValidationError("Invalid medical transform fit provenance")
    resampling = record["resampling"]
    if resampling is not None and (
        not isinstance(resampling, dict)
        or resampling.keys() != {"interpolation", "output_type", "outside", "outside_value"}
        or resampling["interpolation"] not in ("nearest", "linear", "bspline")
        or resampling["output_type"] not in ("source", "float32", "float64")
        or resampling["outside"] not in ("constant", "nearest_edge")
        or not _finite_number(resampling["outside_value"])
    ):
        raise ValidationError("Invalid medical transform resampling settings")
    check_sha256(record["revision"], "revision")
    if digest({k: v for k, v in record.items() if k != "revision"}) != record["revision"]:
        raise ValidationError("Medical transform revision does not match its contents", "revision")
    return matrix


def read_transform_record(record):
    return _read_record(record, allow_chain=True)


def _native_stage(sitk, record, dimension):
    if record["model"] == TRANSFORM_MODEL:
        matrix = np.asarray(record["matrix"], dtype=np.float64)
        return medical_affine_transform(sitk, matrix, dimension, "transform")
    spline = record["spline"]
    grid = spline["grid"]
    shape = (dimension, *reversed(grid["size_xyz"]))
    channels = []
    for samples in np.asarray(spline["coefficients"], dtype=np.float64).reshape(shape):
        image = sitk.GetImageFromArray(samples)
        set_information(image, {"model": META_MODEL, **grid})
        channels.append(image)
    return sitk.BSplineTransform(channels, spline["order"])


def transform_for_images(sitk, record, reference, moving):
    matrix = read_transform_record(record)
    if record["fixed_grid"] != geometry(reference):
        raise ValidationError(
            "Medical transform fixed grid differs from the reference image", "reference"
        )
    if record["moving_grid"] != geometry(moving):
        raise ValidationError(
            "Medical transform moving grid differs from the moving image", "image"
        )
    dimension = reference.GetDimension()
    if record["model"] != COMPOSITE_MODEL:
        return _native_stage(sitk, record, dimension), matrix
    chain = sitk.CompositeTransform(dimension)
    # Records list stages in point traversal order. ITK applies the back first.
    for stage in reversed(record["stages"]):
        chain.AddTransform(_native_stage(sitk, stage, dimension))
    return chain, None


class ComposeMedicalTransforms(Block):
    type_id, title = "sitk.compose_transforms", "Compose medical transforms"
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
    description = "Chain grid-bound transforms for a single resampling pass."
    inputs = (Port("first", "data"), Port("second", "data"))
    outputs = (Port("record", "data"), Port("info", "data"))
    input_help = {
        "first": "Transform applied first to points on the final reference grid.",
        "second": "Transform from the first stage's moving grid toward the source image.",
    }
    output_help = {"record": "Ordered transform chain with the final stage's intensity settings."}
    process_inputs_readonly = parallel_safe = True

    def process(self, inputs):
        stages = []
        for name in ("first", "second"):
            record = inputs[name]
            read_transform_record(record)
            stages.extend(record["stages"] if record["model"] == COMPOSITE_MODEL else (record,))
        if len(stages) > _MAX_STAGES:
            raise ValidationError(f"Medical composite supports at most {_MAX_STAGES} stages")
        _check_stage_links(stages)
        record = _record(
            COMPOSITE_MODEL,
            stages,
            stages[0]["fixed_grid"],
            stages[-1]["moving_grid"],
            {
                "block_type": self.type_id,
                "backend": "OpenCVDataflowGUI",
                "backend_version": "1",
                "settings": {},
                "diagnostics": {},
            },
            stages[-1]["resampling"],
        )
        info = {
            "revision": record["revision"],
            "stage_count": len(stages),
            "stage_revisions": [stage["revision"] for stage in stages],
        }
        return Result({"record": record, "info": info})


def _path(block):
    value = block.parameters["path"]
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValidationError("Choose a medical transform .json file", "path")
    path = Path(value)
    if path.suffix.lower() != ".json":
        raise ValidationError("Choose a medical transform .json file", "path")
    if path.is_absolute():
        return path
    if block.project_dir is None:
        raise ValidationError("Save the project or use an absolute transform path", "path")
    root = Path(block.project_dir).resolve()
    if path.anchor or ".." in path.parts or not (root / path).resolve().is_relative_to(root):
        raise ValidationError(
            "Relative medical transform paths must stay in the project folder", "path"
        )
    return root / path


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate medical transform field: {key}")
        fields[key] = value
    return fields


def _reject_constant(value):
    raise ValueError(f"Nonfinite medical transform number: {value}")


def _artifact_info(record, raw):
    return {
        "revision": record["revision"],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "fit_type": record["fit"]["block_type"],
        "model": record["model"],
    }


class SaveMedicalTransform(Block):
    type_id, title = "sitk.save_transform", "Save medical transform record"
    category, block_type, subtype = "SimpleITK", "Output", "Geometry"
    description = "Write a fitted or composed grid-bound transform to a new JSON file."
    inputs, outputs = (Port("record", "data"),), (Port("info", "data"),)
    defaults = {"path": "medical.transform.json"}
    parameter_help = {"path": "New transform JSON file. Relative paths use the project folder."}
    input_help = {"record": "Transform record from a medical registration or composition block."}
    preview_safe = False

    def process(self, inputs):
        record = inputs["record"]
        read_transform_record(record)
        raw = (json.dumps(record, allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if len(raw) > MAX_TRANSFORM_BYTES:
            raise ValidationError("Medical transform JSON exceeds 2 MiB", "record")
        path = _path(self)
        temporary = None
        try:
            with NamedTemporaryFile(
                dir=path.parent, prefix=".sitk-transform-", delete=False
            ) as out:
                temporary = Path(out.name)
                out.write(raw)
                out.flush()
                os.fsync(out.fileno())
            os.link(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return Result(
            {"info": _artifact_info(record, raw)}, message=f"Saved medical transform {path.name}"
        )


class LoadMedicalTransform(Block):
    type_id, title = "sitk.load_transform", "Load medical transform record"
    category, block_type, subtype = "SimpleITK", "Input", "Geometry"
    description = "Read a verified transform record for replay on its calibrated grids."
    outputs = (Port("record", "data"), Port("transform", "data"), Port("info", "data"))
    defaults = {"path": "", "expected_sha256": ""}
    project_asset_parameters = (*Block.project_asset_parameters, "path")
    parameter_help = {
        "path": "Transform JSON file. Save As copies a project-contained relative record.",
        "expected_sha256": "Optional exact lowercase SHA-256 of the JSON file.",
    }
    output_help = {
        "record": "Connect to a medical resampler to check both image grids before replay.",
        "transform": "Bare fixed-to-moving matrix for affine records only.",
    }

    def project_assets(self):
        assets = super().project_assets()
        path = self.parameters["path"]
        if isinstance(path, str) and Path(path).is_absolute():
            assets.remove(path)
        return assets

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["expected_sha256"] != "":
            check_sha256(p["expected_sha256"], "expected_sha256")

    def process(self, inputs):
        path = _path(self)
        with path.open("rb") as source:
            raw = source.read(MAX_TRANSFORM_BYTES + 1)
        if len(raw) > MAX_TRANSFORM_BYTES:
            raise ValidationError("Medical transform JSON exceeds 2 MiB", "path")
        expected = self.parameters["expected_sha256"]
        if expected and hashlib.sha256(raw).hexdigest() != expected:
            raise ValidationError(
                "Medical transform file differs from expected bytes", "expected_sha256"
            )
        try:
            record = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_unique_fields,
                parse_constant=_reject_constant,
            )
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise ValidationError(f"Invalid medical transform JSON: {exc}", "path") from exc
        matrix = read_transform_record(record)
        return Result(
            {
                "record": record,
                "transform": NO_VALUE if matrix is None else matrix.tolist(),
                "info": _artifact_info(record, raw),
            },
            message=f"Loaded medical transform {path.name}",
        )
