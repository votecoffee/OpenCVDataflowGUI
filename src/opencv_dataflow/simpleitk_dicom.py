"""GDCM acquisition for bounded, uniform single-frame DICOM series."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .simpleitk_image import MedicalImage, check_allocation, geometry, pixel_types, sitk_module

_MAX_DIRECTORY_ENTRIES = 4096
_MAX_SLICES = 2048
_ORIENTATION_TOLERANCE = 1e-5
_TAG_LIMIT_BYTES = 512 * 1024
_UID = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_TAG = re.compile(r"[0-9a-f]{4}\|[0-9a-f]{4}")
_STUDY, _SERIES, _FRAME = "0020|000d", "0020|000e", "0020|0052"
_SOP_CLASS, _SOP_INSTANCE = "0008|0016", "0008|0018"
_ORIENTATION, _POSITION, _SPACING = "0020|0037", "0020|0032", "0028|0030"
_GEOMETRY_TAGS = (_ORIENTATION, _POSITION, _SPACING)
_IDENTITY_TAGS = (_STUDY, _SERIES, _FRAME, _SOP_CLASS, "0008|0060")
_DEFAULT_TAGS = (
    *_IDENTITY_TAGS,
    _SOP_INSTANCE,
    *_GEOMETRY_TAGS,
    "0020|0013",  # Instance Number
    "0018|0050",  # Slice Thickness
    "0028|1052",  # Rescale Intercept
    "0028|1053",  # Rescale Slope
)


def _is_uid(value):
    return isinstance(value, str) and 1 <= len(value) <= 64 and _UID.fullmatch(value) is not None


def _file_revision(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _vector(tags, key, count, filename):
    try:
        values = np.asarray([float(value) for value in tags.get(key, "").split("\\")])
        if len(values) == count and np.isfinite(values).all():
            return values
    except ValueError:
        pass
    raise ValidationError(f"{filename} needs {count} finite values for DICOM tag {key}")


@dataclass
class _Slice:
    path: Path
    revision: tuple[int, int]
    size_xy: tuple[int, int]
    pixel_id: int
    tags: dict
    position: np.ndarray
    orientation: np.ndarray
    spacing: np.ndarray


def _read_header(sitk, path, requested_tags):
    revision = _file_revision(path)
    header = sitk.ImageFileReader()
    header.SetImageIO("GDCMImageIO")
    header.SetFileName(str(path))
    header.ReadImageInformation()
    size = header.GetSize()
    frames = header.GetMetaData("0028|0008").strip() if header.HasMetaDataKey("0028|0008") else "1"
    try:
        frame_count = int(frames)
    except ValueError:
        raise ValidationError(f"{path.name} has an invalid DICOM frame count") from None
    if len(size) not in (2, 3) or (len(size) == 3 and size[2] != 1) or frame_count != 1:
        raise ValidationError(f"{path.name} must contain a single 2D DICOM frame")
    if header.GetNumberOfComponents() != 1:
        raise ValidationError(f"{path.name} must contain scalar DICOM samples")
    tags = {
        key: header.GetMetaData(key).strip(" \0")
        for key in requested_tags
        if header.HasMetaDataKey(key)
    }
    patient_orientation = (
        header.GetMetaData("0010|2210").strip() if header.HasMetaDataKey("0010|2210") else ""
    )
    if patient_orientation not in ("", "BIPED"):
        raise ValidationError(f"{path.name} uses an unsupported anatomical orientation")
    for key in (_STUDY, _SERIES, _SOP_CLASS, _SOP_INSTANCE):
        if not _is_uid(tags.get(key)):
            raise ValidationError(f"{path.name} needs a valid DICOM UID in tag {key}")
    if tags.get(_FRAME) and not _is_uid(tags[_FRAME]):
        raise ValidationError(f"{path.name} has an invalid frame-of-reference UID")
    position = _vector(tags, _POSITION, 3, path.name)
    orientation = _vector(tags, _ORIENTATION, 6, path.name).reshape(2, 3)
    spacing = _vector(tags, _SPACING, 2, path.name)[::-1]  # DICOM stores row then column spacing.
    if np.any(spacing <= 0):
        raise ValidationError(f"{path.name} needs positive DICOM pixel spacing")
    if not np.allclose(orientation @ orientation.T, np.eye(2), rtol=0, atol=_ORIENTATION_TOLERANCE):
        raise ValidationError(f"{path.name} has nonorthonormal DICOM orientation axes")
    return _Slice(
        path, revision, size[:2], header.GetPixelID(), tags, position, orientation, spacing
    )


def _stack_geometry(headers, series_uid, tolerance):
    first = headers[0]
    identities = tuple(first.tags.get(tag, "") for tag in _IDENTITY_TAGS)
    instances = set()
    for section in headers:
        filename = section.path.name
        if section.tags[_SERIES] != series_uid or (
            tuple(section.tags.get(tag, "") for tag in _IDENTITY_TAGS) != identities
        ):
            raise ValidationError(f"{filename} has a different DICOM series, study, frame or type")
        instance_uid = section.tags[_SOP_INSTANCE]
        if instance_uid in instances:
            raise ValidationError(f"{filename} repeats a DICOM SOP instance UID")
        instances.add(instance_uid)
        if section.size_xy != first.size_xy or section.pixel_id != first.pixel_id:
            raise ValidationError(
                f"{filename} has different slice dimensions or decoded sample type"
            )
        if not np.allclose(
            section.orientation, first.orientation, rtol=0, atol=_ORIENTATION_TOLERANCE
        ):
            raise ValidationError(f"{filename} has a different DICOM slice orientation")
        if np.any(np.abs(section.spacing - first.spacing) * np.asarray(first.size_xy) > tolerance):
            raise ValidationError(f"{filename} has different in-plane pixel spacing")

    x, y = first.orientation
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    positions = np.asarray([header.position for header in headers])
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = positions - positions[0]
        projected = offsets @ z
        normal_distances = projected if projected[-1] >= 0 else -projected
        gaps = np.diff(normal_distances)
        if not np.isfinite(normal_distances).all() or np.any(gaps <= 1e-6):
            raise ValidationError("GDCM order contains duplicate or non-monotonic slice positions")
        spacing_z = float(normal_distances[-1] / (len(headers) - 1))
        z = z if projected[-1] >= 0 else -z
        ideal = np.arange(len(headers))[:, None] * spacing_z * z
        residual = np.hypot.reduce(offsets - ideal, axis=1)
    if (
        not np.isfinite(residual).all()
        or residual.max() > tolerance
        or (not np.allclose(gaps, spacing_z, rtol=0, atol=tolerance))
    ):
        raise ValidationError("DICOM slices have irregular spacing or a tilted/drifting origin")
    return {
        "size_xyz": [*first.size_xy, len(headers)],
        "origin_xyz": first.position,
        "spacing_xyz": [*first.spacing, spacing_z],
        "direction_xyz": np.column_stack((x, y, z)).ravel(),
    }, positions


def _check_decoded_grid(volume, expected, positions, pixel_id, tolerance):
    actual = geometry(volume)
    if (
        volume.GetPixelID() != pixel_id
        or actual["size_xyz"] != expected["size_xyz"]
        or any(
            not np.allclose(actual[key], expected[key], rtol=0, atol=limit)
            for key, limit in (
                ("origin_xyz", tolerance),
                ("spacing_xyz", tolerance),
                ("direction_xyz", _ORIENTATION_TOLERANCE),
            )
        )
    ):
        raise ValidationError("Decoded DICOM grid differs from the checked stack")
    decoded_positions = np.asarray(
        [volume.TransformIndexToPhysicalPoint((0, 0, index)) for index in range(len(positions))]
    )
    distances = np.hypot.reduce(decoded_positions - positions, axis=1)
    if not np.isfinite(distances).all() or distances.max() > tolerance:
        raise ValidationError("Decoded volume does not preserve DICOM slice origins")


class ReadDicomSeries(Block):
    type_id, title = "input.simpleitk_dicom_series", "Read DICOM series"
    category, block_type, subtype = "SimpleITK", "Input", "I/O"
    description = "Load one checked DICOM stack as a physical SimpleITK volume."
    inputs = (Port("series_uid", "data", required=False, required_when_connected=True),)
    input_help = {
        "series_uid": "Select a series from the configured folder, overriding the parameter."
    }
    outputs = (Port("image", "sitk"), Port("info", "data"), Port("slices", "data"))
    defaults = {
        "directory": "",
        "path_base": "project",
        "series_uid": "",
        "position_tolerance_mm": 0.01,
        "extra_tags": [],
    }
    parameter_choices = {"path_base": ("project", "working_directory")}
    parameter_ranges = {"position_tolerance_mm": NumericRange(1e-6, 1.0)}
    parameter_help = {
        "directory": "Folder containing individual DICOM slices. Searches this folder only.",
        "series_uid": "Choose a Series Instance UID from Info. Blank accepts a single series.",
        "position_tolerance_mm": "Maximum error in physical slice positions and spacing in mm.",
        "extra_tags": "Up to 16 public DICOM keys in lowercase group|element notation.",
    }
    output_help = {
        "image": "Scalar volume on the checked native physical grid, including GDCM rescaling.",
        "info": "Available series UIDs and selected volume identity and geometry.",
        "slices": "Ordered slice filenames, physical origins and selected header tags.",
    }
    preview_safe = False

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["directory"], str) or "\0" in p["directory"]:
            raise ValidationError("Enter a DICOM directory path", "directory")
        if p["series_uid"] != "" and not _is_uid(p["series_uid"]):
            raise ValidationError("Enter a DICOM Series Instance UID", "series_uid")
        tags = p["extra_tags"]
        if (
            not isinstance(tags, list)
            or len(tags) > 16
            or any(
                not isinstance(tag, str) or not _TAG.fullmatch(tag) or int(tag[:4], 16) % 2 != 0
                for tag in tags
            )
        ):
            raise ValidationError(
                "Use up to 16 lowercase public DICOM group|element keys", "extra_tags"
            )

    def _directory(self):
        p = self.parameters
        if not p["directory"].strip():
            raise ValidationError("Choose a DICOM directory", "directory")
        directory = Path(p["directory"])
        if not directory.is_absolute() and p["path_base"] == "project":
            if self.project_dir is None:
                raise ValidationError("Save or open the project to use a relative DICOM folder")
            directory = self.project_dir / directory
        if not directory.is_dir():
            raise ValidationError("DICOM directory does not exist", "directory")
        for count, _ in enumerate(directory.iterdir(), 1):
            if count > _MAX_DIRECTORY_ENTRIES:
                raise ValidationError("DICOM folder exceeds 4096 entries", "directory")
        return directory

    def _without_volume(self, uids, code, message):
        return Result(
            {"image": NO_VALUE, "info": {"available_series_uids": uids}, "slices": NO_VALUE},
            passed=False,
            fail_reasons=[{"code": code, "message": message}],
            message=message,
        )

    def process(self, inputs):
        sitk = sitk_module()
        directory = self._directory()
        uid = inputs.get("series_uid", self.parameters["series_uid"])
        if "series_uid" in inputs and not _is_uid(uid):
            raise ValidationError(
                "Wired series_uid must be a DICOM Series Instance UID", "series_uid"
            )
        uids = sorted(sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory)))
        if not uids or (uid and uid not in uids):
            return self._without_volume(uids, "dicom_series_not_found", "DICOM series not found")
        if not uid and len(uids) != 1:
            return self._without_volume(
                uids, "dicom_series_selection", "Choose a DICOM series UID from Info"
            )
        uid = uid or uids[0]
        paths = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), uid)
        if not 2 <= len(paths) <= _MAX_SLICES:
            raise ValidationError(
                "DICOM series must contain 2 to 2048 single-frame slices", "series_uid"
            )
        selected_tags = (*_DEFAULT_TAGS, *self.parameters["extra_tags"])
        headers, tag_bytes = [], 0
        for filename in paths:
            if self._cancelled():
                return self._without_volume(uids, "dicom_cancelled", "DICOM acquisition cancelled")
            header = _read_header(sitk, Path(filename), selected_tags)
            tag_bytes += sum(len(value.encode("utf-8")) for value in header.tags.values())
            if tag_bytes > _TAG_LIMIT_BYTES:
                raise ValidationError("DICOM tags exceed the reporting limit", "extra_tags")
            headers.append(header)

        tolerance = float(self.parameters["position_tolerance_mm"])
        expected, positions = _stack_geometry(headers, uid, tolerance)
        first = headers[0]
        dtype = pixel_types().get(first.pixel_id)
        if dtype is None:
            raise ValidationError("DICOM needs a supported real scalar sample type")
        check_allocation(expected["size_xyz"], 1, dtype.itemsize)
        decoder = sitk.ImageSeriesReader()
        decoder.SetImageIO("GDCMImageIO")
        decoder.SetFileNames(paths)
        decoder.SetOutputPixelType(first.pixel_id)

        def abort_when_stopped():
            if self._cancelled():
                decoder.Abort()

        decoder.AddCommand(sitk.sitkProgressEvent, abort_when_stopped)
        try:
            volume = decoder.Execute()
        except RuntimeError:
            if not self._cancelled():
                raise
            return self._without_volume(uids, "dicom_cancelled", "DICOM acquisition cancelled")
        finally:
            decoder.RemoveAllCommands()
        if self._cancelled():
            return self._without_volume(uids, "dicom_cancelled", "DICOM acquisition cancelled")
        if any(_file_revision(header.path) != header.revision for header in headers):
            raise ValidationError("DICOM source files changed during acquisition")
        _check_decoded_grid(volume, expected, positions, first.pixel_id, tolerance)

        source = {
            "model": "simpleitk_dicom_series_v1",
            "series_uid": uid,
            "study_uid": first.tags[_STUDY],
            "frame_of_reference_uid": first.tags.get(_FRAME) or None,
            "sop_class_uid": first.tags[_SOP_CLASS],
            "modality": first.tags.get("0008|0060", ""),
            "coordinate_system": "LPS",
        }
        payload = {"medical_dicom_series": source}
        image = MedicalImage(volume, payload)
        return Result(
            {
                "image": image,
                "info": {**image.describe(), **source, "available_series_uids": uids},
                "slices": [
                    {
                        "index": index,
                        "filename": h.path.name,
                        "position_xyz": h.position.tolist(),
                        "tags": h.tags,
                    }
                    for index, h in enumerate(headers)
                ],
            },
            payloads={"image": payload},
            message=f"Read {len(headers)} DICOM slices",
        )
