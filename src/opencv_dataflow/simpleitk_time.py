"""Read a spatial volume from an explicit XYZT source without conflating pixels and time."""

import json
import math
import stat
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .replay import ReplaySource
from .simpleitk_image import (
    META_MODEL,
    MedicalImage,
    check_allocation,
    pixel_types,
    sitk_module,
    validate_metadata,
)
from .simpleitk_sidecars import has_inline_medical_pixels, medical_file_suffix
from .simpleitk_tiles import inspect_inline_metaimage
from .tiff_page_access import file_stamp

_MIB = 1024**2
_MAX_FRAMES = 4096
_TIME_UNITS = ("unspecified", "seconds", "milliseconds", "microseconds")


@dataclass(frozen=True)
class _FramePlan:
    path: Path
    image_io: str
    stamp: tuple
    indices: range
    grid: dict
    source: dict
    time_unit: str
    streaming: bool
    frame_bytes: int
    decoded_bytes_per_read: int

    def ensure_current(self):
        if file_stamp(self.path.stat()) != self.stamp:
            raise ValidationError("The 4D source changed during replay. Reset flow state.", "path")


def _reader(sitk, path, image_io):
    reader = sitk.ImageFileReader()
    reader.SetImageIO(image_io)
    reader.SetFileName(str(path))
    return reader


def _nifti_time_unit(reader):
    # ITK reports NIfTI temporal origin and spacing normalized to seconds for these three codes.
    code = int(reader.GetMetaData("xyzt_units")) & 0x38
    if code == 0:
        return "unspecified"
    if code in (8, 16, 24):
        return "seconds"
    raise ValidationError("NIfTI fourth axis has a non-time unit", "path")


def _plan_frames(sitk, path, p):
    suffix = medical_file_suffix(path)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValidationError("Choose a regular 4D medical image file", "path")
    stamp = file_stamp(before)
    stored_bytes = None
    if suffix == ".mha":
        image_io = "MetaImageIO"
        stamp, stored_bytes = inspect_inline_metaimage(path)
    elif suffix in (".nii", ".nii.gz") and has_inline_medical_pixels(path, suffix):
        image_io = "NiftiImageIO"
    else:
        raise ValidationError("Use inline uncompressed .mha or single-file .nii/.nii.gz", "path")

    reader = _reader(sitk, path, image_io)
    reader.ReadImageInformation()
    shape = reader.GetSize()
    dtype = pixel_types().get(reader.GetPixelID())
    components = reader.GetNumberOfComponents()
    if len(shape) != 4 or not 1 <= shape[3] <= 2**31 - 1 or dtype is None:
        raise ValidationError("Use a native 4D XYZT real-valued medical image", "path")
    check_allocation(list(shape[:3]), components, dtype.itemsize)

    origin, spacing = reader.GetOrigin(), reader.GetSpacing()
    direction = np.asarray(reader.GetDirection()).reshape(4, 4)
    time_direction = float(direction[3, 3])
    if (
        not math.isfinite(origin[3])
        or not math.isfinite(spacing[3])
        or spacing[3] <= 0
        or not np.allclose(direction[:3, 3], 0, rtol=0, atol=1e-10)
        or not np.allclose(direction[3, :3], 0, rtol=0, atol=1e-10)
        or time_direction not in (-1.0, 1.0)
        or not math.isfinite(origin[3] + time_direction * spacing[3] * (shape[3] - 1))
    ):
        raise ValidationError(
            "The time axis must have finite coordinates and be separate from XYZ", "path"
        )
    grid = {
        "size_xyz": list(shape[:3]),
        "origin_xyz": list(origin[:3]),
        "spacing_xyz": list(spacing[:3]),
        "direction_xyz": direction[:3, :3].reshape(-1).tolist(),
    }
    validate_metadata({"model": META_MODEL, "dimension": 3, **grid})
    time_unit = p["metaimage_time_unit"] if suffix == ".mha" else _nifti_time_unit(reader)
    frame_bytes = math.prod(shape[:3]) * components * dtype.itemsize
    full_bytes = frame_bytes * shape[3]
    if stored_bytes is not None and stored_bytes < full_bytes:
        raise ValidationError("MetaImage pixel data is shorter than its declared 4D volume", "path")
    streaming = reader.CanStreamRead()
    if not streaming and (suffix == ".mha" or p["read_policy"] == "require_streaming"):
        raise ValidationError(
            "This source does not support native frame streaming", "path", "read_policy"
        )
    decoded_bytes = frame_bytes if streaming else full_bytes
    if decoded_bytes > p["maximum_decode_mib"] * _MIB:
        raise ValidationError(
            "Native frame read exceeds Maximum decode MiB, including full-source fallback",
            "maximum_decode_mib",
        )

    start, stride = int(p["first_frame"]), int(p["frame_stride"])
    last_available = shape[3] - 1
    if start > last_available:
        raise ValidationError(f"First frame must be at most {last_available}", "first_frame")
    stop = shape[3]
    if p["frame_count"]:
        last_requested = start + (int(p["frame_count"]) - 1) * stride
        if last_requested > last_available:
            raise ValidationError(
                "The requested frame range extends past the source", "frame_count", "frame_stride"
            )
        stop = last_requested + 1
    indices = range(start, stop, stride)
    if len(indices) > _MAX_FRAMES:
        raise ValidationError(
            "Select at most 4096 frames per traversal", "frame_count", "frame_stride"
        )
    if decoded_bytes * len(indices) > p["maximum_replay_mib"] * _MIB:
        raise ValidationError(
            "Frame traversal exceeds Maximum replay MiB", "maximum_replay_mib", "frame_count"
        )

    source = {
        "size_xyzt": list(shape),
        "origin_xyzt": list(origin),
        "spacing_xyzt": list(spacing),
        "direction_xyzt": direction.reshape(-1).tolist(),
        "components": components,
        "dtype": dtype.name,
        "pixel_type": sitk.GetPixelIDValueAsString(reader.GetPixelID()),
    }
    plan = _FramePlan(
        path,
        image_io,
        stamp,
        indices,
        grid,
        source,
        time_unit,
        streaming,
        frame_bytes,
        decoded_bytes,
    )
    plan.ensure_current()
    return plan


class ReadMedicalFrames(ReplaySource):
    type_id, title = "input.simpleitk_frames", "Read medical time frames"
    category, block_type, subtype = "SimpleITK", "Input", "I/O"
    description = "Select a 3D frame or replay a range from a checked 4D medical time series."
    outputs = (Port("image", "sitk"), Port("info", "data"))
    defaults = {
        "path": "",
        "path_base": "project",
        "first_frame": 0,
        "frame_count": 1,
        "frame_stride": 1,
        "repeat": "stop",
        "metaimage_time_unit": "unspecified",
        "read_policy": "stream_or_bounded",
        "maximum_decode_mib": 128,
        "maximum_replay_mib": 4096,
    }
    parameter_choices = {
        "path_base": ("project", "working_directory"),
        "repeat": ("stop", "loop"),
        "metaimage_time_unit": _TIME_UNITS,
        "read_policy": ("stream_or_bounded", "require_streaming"),
    }
    parameter_ranges = {
        "first_frame": NumericRange(0, 2**31 - 1, whole=True),
        "frame_count": NumericRange(0, _MAX_FRAMES, whole=True),
        "frame_stride": NumericRange(1, 2**31 - 1, whole=True),
        "maximum_decode_mib": NumericRange(1, 256, whole=True),
        "maximum_replay_mib": NumericRange(1, 65536, whole=True),
    }
    parameter_help = {
        "path": "4D XYZT inline uncompressed .mha or single-file .nii/.nii.gz.",
        "first_frame": "Zero-based index of the first selected time frame.",
        "frame_count": "Number of frames. Zero selects through the end at the chosen stride.",
        "frame_stride": "Number of source frames to advance per activation.",
        "repeat": "Stop after the selected frames or loop. Reset flow state to reopen the source.",
        "metaimage_time_unit": "Time unit attached to MetaImage coordinates.",
        "read_policy": "Require native streaming or permit a bounded full-source decode.",
        "maximum_decode_mib": "Decoded sample bytes per read, including any full-source decode.",
        "maximum_replay_mib": "Total decoded sample bytes per traversal, including fallback reads.",
    }
    output_help = {
        "image": "Native 3D frame with the original spatial grid and scalar or vector pixel type.",
        "info": "Source XYZT geometry, frame index, time coordinate with units, and read budget.",
    }
    preview_safe = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str) or "\0" in p["path"]:
            raise ValidationError("Enter a 4D medical image path", "path")

    def reset_runtime(self):
        self._sequence = {"signature": None, "plan": None, "cursor": 0, "finished": False}

    def snapshot_runtime(self):
        return self._sequence.copy()

    def restore_runtime(self, snapshot):
        self._sequence = snapshot.copy()

    def copy_runtime_from(self, other):
        self.restore_runtime(other.snapshot_runtime())

    @property
    def exhausted(self):
        return self.finite_source and self._sequence["finished"]

    def issue_source_ticket(self):
        p = self.parameters
        signature = (json.dumps(p, sort_keys=True), self.project_dir)
        if signature != self._sequence["signature"]:
            self.reset_runtime()
            self._sequence.update(signature=signature, finished=True)
            if not p["path"].strip():
                raise ValidationError("Choose a 4D medical image path", "path")
            path = Path(p["path"])
            if p["path_base"] == "project" and not path.is_absolute():
                if self.project_dir is None:
                    raise ValidationError("Save or open the project to use a relative file", "path")
                path = self.project_dir / path
            plan = _plan_frames(sitk_module(), path.resolve(strict=True), p)
            self._sequence.update(plan=plan, selected=plan.path, finished=False)
        state = self._sequence
        if state["finished"]:
            return None
        plan = state["plan"]
        cursor = state["cursor"] % len(plan.indices)
        try:
            plan.ensure_current()
            ticket = super().issue_source_ticket()
        except OSError, ValueError:
            state["finished"] = True
            raise
        state["cursor"] = cursor + 1
        state["finished"] = self.finite_source and state["cursor"] == len(plan.indices)
        if self.ticket_settings["mode"] == "auto_number":
            ticket.update(
                kind="string",
                value=f"{plan.path.name}#frame={plan.indices[cursor]}",
                session=f"{ticket['session']}:file:{ticket['sequence']}",
            )
        return ticket

    def process(self, inputs):
        if self._source_ticket is None:
            return Result(
                {"image": NO_VALUE, "info": NO_VALUE}, message="Medical time replay complete"
            )
        plan = self._sequence["plan"]
        ordinal = self._sequence["cursor"]
        index = plan.indices[ordinal - 1]
        reader = _reader(sitk_module(), plan.path, plan.image_io)
        reader.SetExtractIndex([0, 0, 0, index])
        reader.SetExtractSize([*plan.grid["size_xyz"], 0])
        try:
            image = reader.Execute()
            plan.ensure_current()
            frame = MedicalImage(image)
            grid = plan.grid
            if (
                image.GetSize() != tuple(grid["size_xyz"])
                or image.GetNumberOfComponentsPerPixel() != plan.source["components"]
                or image.GetPixelIDTypeAsString() != plan.source["pixel_type"]
                or not np.allclose(image.GetOrigin(), grid["origin_xyz"], rtol=0, atol=1e-6)
                or not np.allclose(image.GetSpacing(), grid["spacing_xyz"], rtol=0, atol=1e-6)
                or not np.allclose(image.GetDirection(), grid["direction_xyz"], rtol=0, atol=1e-6)
            ):
                raise ValidationError(
                    "Decoded medical frame differs from the planned spatial grid or type"
                )
        except OSError, RuntimeError, ValueError:
            self._sequence["finished"] = True
            raise
        origin = plan.source["origin_xyzt"][3]
        spacing = plan.source["spacing_xyzt"][3]
        direction = plan.source["direction_xyzt"][15]
        info = {
            "model": "simpleitk_time_frame_v1",
            "filename": plan.path.name,
            "source": plan.source,
            "spatial_grid": grid,
            "source_frame_index": index,
            "selection_ordinal": ordinal,
            "selection_count": len(plan.indices),
            "time": {
                "axis": 3,
                "coordinate": origin + direction * spacing * index,
                "origin": origin,
                "spacing": spacing,
                "direction": direction,
                "unit": plan.time_unit,
            },
            "streaming": plan.streaming,
            "frame_bytes": plan.frame_bytes,
            "maximum_decoded_bytes_for_read": plan.decoded_bytes_per_read,
            "maximum_decoded_bytes_for_traversal": plan.decoded_bytes_per_read * len(plan.indices),
        }
        return Result(
            {"image": frame, "info": info},
            payloads={"image": {"medical_time": info}},
            message=f"Frame {index} · {ordinal}/{len(plan.indices)} · {plan.path.name}",
        )
