"""Versioned, grid-bound JSON for replaying fitted medical transforms."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .calibration_revisions import check_sha256, digest
from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .simpleitk_image import META_MODEL, geometry, medical_affine, validate_metadata

TRANSFORM_MODEL = "simpleitk_transform_v1"
MAX_TRANSFORM_BYTES = 128 * 1024
_FIELDS = {
    "model",
    "direction",
    "matrix",
    "fixed_grid",
    "moving_grid",
    "fit",
    "resampling",
    "revision",
}
_GRID_FIELDS = {"dimension", "size_xyz", "origin_xyz", "spacing_xyz", "direction_xyz"}


def transform_record(matrix, fixed_grid, moving_grid, fit, resampling):
    record = {
        "model": TRANSFORM_MODEL,
        "direction": "fixed_to_moving",
        "matrix": matrix,
        "fixed_grid": fixed_grid,
        "moving_grid": moving_grid,
        "fit": fit,
        "resampling": resampling,
    }
    record["revision"] = digest(record)
    return record


def read_transform_record(record):
    if (
        not isinstance(record, dict)
        or record.keys() != _FIELDS
        or record["model"] != TRANSFORM_MODEL
        or record["direction"] != "fixed_to_moving"
    ):
        raise ValidationError("Expected a fixed-to-moving SimpleITK transform record")
    for field in ("fixed_grid", "moving_grid"):
        grid = record[field]
        if not isinstance(grid, dict) or grid.keys() != _GRID_FIELDS:
            raise ValidationError("Medical transform needs complete fixed and moving grid geometry")
        validate_metadata({"model": META_MODEL, **grid})
    dimension = record["fixed_grid"]["dimension"]
    matrix = medical_affine(record["matrix"], "matrix")
    if (
        record["moving_grid"]["dimension"] != dimension
        or matrix is None
        or matrix.shape != (dimension + 1, dimension + 1)
    ):
        raise ValidationError("Medical transform matrix must match both grid dimensions")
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
        or type(resampling["outside_value"]) not in (int, float)
    ):
        raise ValidationError("Invalid medical transform resampling settings")
    check_sha256(record["revision"], "revision")
    if digest({k: v for k, v in record.items() if k != "revision"}) != record["revision"]:
        raise ValidationError("Medical transform revision does not match its contents", "revision")
    return matrix


def transform_for_images(record, reference, moving):
    matrix = read_transform_record(record)
    if record["fixed_grid"] != geometry(reference):
        raise ValidationError(
            "Medical transform fixed grid differs from the reference image", "reference"
        )
    if record["moving_grid"] != geometry(moving):
        raise ValidationError(
            "Medical transform moving grid differs from the moving image", "image"
        )
    return matrix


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
    }


class SaveMedicalTransform(Block):
    type_id, title = "sitk.save_transform", "Save medical transform record"
    category, block_type, subtype = "SimpleITK", "Output", "Geometry"
    description = "Write a fitted, grid-bound medical transform to a new JSON file."
    inputs, outputs = (Port("record", "data"),), (Port("info", "data"),)
    defaults = {"path": "medical.transform.json"}
    parameter_help = {"path": "New transform JSON file. Relative paths use the project folder."}
    input_help = {"record": "Transform record output from a medical registration block."}
    preview_safe = False

    def process(self, inputs):
        record = inputs["record"]
        read_transform_record(record)
        raw = (json.dumps(record, allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if len(raw) > MAX_TRANSFORM_BYTES:
            raise ValidationError("Medical transform JSON exceeds 128 KiB", "record")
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
        "transform": "Bare fixed-to-moving matrix for stages that check their own grids.",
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
            raise ValidationError("Medical transform JSON exceeds 128 KiB", "path")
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
            {"record": record, "transform": matrix.tolist(), "info": _artifact_info(record, raw)},
            message=f"Loaded medical transform {path.name}",
        )
