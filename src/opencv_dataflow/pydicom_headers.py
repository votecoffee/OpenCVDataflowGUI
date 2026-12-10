"""Bounded Part 10 DICOM inspection with explicit frame metadata provenance."""

import math
import os
from collections.abc import Sequence
from pathlib import Path

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .tiff_page_access import file_stamp

_INSTANCE_TAGS = (
    "SOPClassUID", "SOPInstanceUID", "StudyInstanceUID", "SeriesInstanceUID",
    "FrameOfReferenceUID", "AnatomicalOrientationType", "Modality", "InstanceNumber",
)
_SAMPLE_TAGS = (
    "Rows", "Columns", "SamplesPerPixel", "PhotometricInterpretation", "PlanarConfiguration",
    "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation",
)
_COMPRESSION_TAGS = ("LossyImageCompression", "LossyImageCompressionRatio", "LossyImageCompressionMethod")
_FRAME_MACROS = (
    ("PlanePositionSequence", (("ImagePositionPatient", 3),)),
    ("PlaneOrientationSequence", (("ImageOrientationPatient", 6),)),
    ("PixelMeasuresSequence", (
        ("PixelSpacing", 2), ("SliceThickness", 1), ("SpacingBetweenSlices", 1),
    )),
    ("PixelValueTransformationSequence", (("RescaleSlope", 1), ("RescaleIntercept", 1))),
    ("FrameVOILUTSequence", (("WindowCenter", 0), ("WindowWidth", 0))),
    ("TemporalPositionSequence", (("TemporalPositionTimeOffset", 1),)),
)
_FRAME_INDICES = ("InStackPositionNumber", "TemporalPositionIndex")
_FRAME_TAGS = tuple(key for _, fields in _FRAME_MACROS for key, _ in fields)
_READ_TAGS = (
    *_INSTANCE_TAGS, *_SAMPLE_TAGS, *_COMPRESSION_TAGS, *_FRAME_TAGS, "NumberOfFrames",
    "SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence", "DimensionIndexSequence",
)


def _pydicom():
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError(
            'Install the pydicom extra in the app environment: pip install ".[pydicom]"'
        ) from exc
    return pydicom


class _HeaderWindow:
    """Restrict native file offsets reachable by the Python metadata parser."""

    def __init__(self, stream, limit):
        self.stream, self.limit = stream, limit
        self.name = stream.name
        self.size = os.fstat(stream.fileno()).st_size

    def _check(self, offset):
        if not 0 <= offset <= self.limit:
            raise ValidationError("DICOM header exceeds Maximum header MiB", "maximum_header_mib")

    def tell(self):
        return self.stream.tell()

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.tell(), os.SEEK_END: self.size}[whence]
        self._check(base + offset)
        return self.stream.seek(base + offset)

    def read(self, size=-1):
        if size < 0:
            size = max(0, self.size - self.tell())
        self._check(self.tell() + size)
        return self.stream.read(size)


def _read_header(stream, limit, *, tags=_READ_TAGS):
    from pydicom.datadict import tag_for_keyword
    from pydicom.filereader import read_dataset, read_preamble

    header = _HeaderWindow(stream, limit)
    read_preamble(header, force=False)
    meta = read_dataset(
        header, is_implicit_VR=False, is_little_endian=True,
        stop_when=lambda tag, *_: tag.group != 0x0002,
    )
    syntax = meta.get("TransferSyntaxUID")
    if syntax is None or not syntax.is_valid or not syntax.is_transfer_syntax:
        raise ValidationError("DICOM file meta needs a recognized Transfer Syntax UID", "path")
    if syntax.is_deflated:
        raise ValidationError(
            "Deflated datasets cannot be inspected with bounded header reads", "path"
        )
    dataset = read_dataset(
        header, is_implicit_VR=syntax.is_implicit_VR, is_little_endian=syntax.is_little_endian,
        stop_when=lambda tag, *_: tag.group >= 0x7FE0,
        specific_tags=[tag_for_keyword(tag) if isinstance(tag, str) else tag for tag in tags],
    )
    for name in ("SOPClassUID", "SOPInstanceUID"):
        uid = dataset.get(name)
        if uid is None or not uid.is_valid or uid != meta.get("MediaStorage" + name):
            raise ValidationError(f"DICOM dataset {name} must match its file meta", "path")
    return dataset, syntax


def _present(value):
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _single_item(dataset, keyword):
    items = dataset.get(keyword) if dataset is not None else None
    if items is None:
        return None
    if len(items) != 1:
        raise ValidationError(f"{keyword} needs one item", "path")
    return items[0]


def _numeric_field(raw, count, name):
    values = raw if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else [raw]
    if (count and len(values) != count) or not 1 <= len(values) <= 16:
        raise ValidationError(f"Invalid value count in DICOM {name}", "path")
    try:
        result = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"DICOM {name} must be numeric", "path") from exc
    if not all(math.isfinite(value) for value in result):
        raise ValidationError(f"DICOM {name} must be finite", "path")
    return result[0] if len(result) == 1 else result


def _frame_count(dataset):
    count = int(dataset.get("NumberOfFrames", 1))
    if count < 1:
        raise ValidationError("DICOM Number of Frames must be positive", "path")
    return count


def _compression_history(dataset):
    history = {}
    for keyword in _COMPRESSION_TAGS:
        value = dataset.get(keyword)
        if not _present(value):
            continue
        if isinstance(value, Sequence) and not isinstance(value, str):
            history[keyword] = [str(item) for item in value]
        else:
            history[keyword] = str(value)
    return {"compression_history": history} if history else {}


def _frame_info(dataset, number):
    frame_count = _frame_count(dataset)
    if not 1 <= number <= frame_count:
        raise ValidationError(f"Frame number must be in 1–{frame_count}", "frame_number")
    frames = dataset.get("PerFrameFunctionalGroupsSequence")
    if frames is not None and len(frames) != frame_count:
        raise ValidationError("Per-frame groups do not match DICOM Number of Frames", "path")
    selected = frames[number - 1] if frames is not None else None
    shared = _single_item(dataset, "SharedFunctionalGroupsSequence")
    values, provenance = {}, {}
    for sequence, entries in _FRAME_MACROS:
        frame_item, shared_item = _single_item(selected, sequence), _single_item(shared, sequence)
        if frame_item is not None and shared_item is not None:
            raise ValidationError(
                f"{sequence} is present in both shared and per-frame groups", "path"
            )
        sources = (("per_frame", frame_item), ("shared", shared_item), ("dataset", dataset))
        for key, count in entries:
            for label, item in sources:
                raw = item.get(key) if item is not None else None
                if _present(raw):
                    values[key] = _numeric_field(raw, count, key)
                    provenance[key] = label
                    break
    frame_content = _single_item(selected, "FrameContentSequence")
    if frame_content is not None:
        for key in _FRAME_INDICES:
            raw = frame_content.get(key)
            if _present(raw):
                value = int(raw)
                if value < 1:
                    raise ValidationError(f"DICOM {key} must be positive", "path")
                values[key] = value
                provenance[key] = "per_frame"
        stack = frame_content.get("StackID")
        if _present(stack):
            values["StackID"] = str(stack)
            provenance["StackID"] = "per_frame"
        dimensions = frame_content.get("DimensionIndexValues")
        if dimensions is not None:
            indices = dimensions if isinstance(dimensions, Sequence) else [dimensions]
            if not 1 <= len(indices) <= 64 or any(int(value) < 1 for value in indices):
                raise ValidationError("DICOM needs 1–64 positive dimension index values", "path")
            values["DimensionIndexValues"] = [int(value) for value in indices]
            provenance["DimensionIndexValues"] = "per_frame"
    return {
        "model": "dicom_frame_metadata_v1",
        "frame_number": number,
        "frame_count": frame_count,
        "attributes": values,
        "provenance": provenance,
        **_compression_history(dataset),
    }


def _available_fields(dataset, fields):
    result = {}
    for key in fields:
        value = dataset.get(key)
        if _present(value):
            result[key] = str(value) if isinstance(value, str) else int(value)
    return result


def _stored_samples(dataset):
    samples = _available_fields(dataset, _SAMPLE_TAGS)
    if any(samples.get(key, 0) < 1 for key in ("Rows", "Columns")):
        raise ValidationError("DICOM image needs positive Rows and Columns", "path")
    return samples


class DicomFileSource(Block):
    category, block_type, subtype = "Input", "Input", "Medical files"
    outputs = (Port("header", "data"),)
    defaults = {"path": "", "path_base": "project", "maximum_header_mib": 8}
    parameter_choices = {"path_base": ("project", "working_directory")}
    parameter_ranges = {
        "maximum_header_mib": NumericRange(1, 32, whole=True),
    }
    parameter_help = {
        "path": "A Part 10 DICOM image file. The extension can be omitted.",
        "maximum_header_mib": "Maximum file offset the metadata parser can read or skip to.",
    }
    output_help = {
        "header": "Instance identity, transfer syntax and stored sample layout.",
    }
    preview_safe = False

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str) or "\0" in p["path"]:
            raise ValidationError("Enter a DICOM file path", "path")

    def _source_path(self):
        p = self.parameters
        if not p["path"].strip():
            raise ValidationError("Choose a DICOM file", "path")
        path = Path(p["path"])
        if not path.is_absolute() and p["path_base"] == "project":
            if self.project_dir is None:
                raise ValidationError(
                    "Save or open the project to use a relative DICOM file", "path"
                )
            path = self.project_dir / path
        if not path.is_file():
            raise ValidationError("Choose an existing DICOM file", "path")
        return path

    def _inspect(self, stream, path, version):
        p = self.parameters
        dataset, syntax = _read_header(stream, int(p["maximum_header_mib"]) * 1024**2)
        header = {
            "model": "dicom_header_v1",
            "backend": {"name": "pydicom", "version": version},
            "filename": path.name,
            "instance": _available_fields(dataset, _INSTANCE_TAGS),
            "transfer_syntax": {"uid": str(syntax), "name": syntax.name},
            "stored_samples": _stored_samples(dataset),
            "frame_count": _frame_count(dataset),
            **_compression_history(dataset),
        }
        return dataset, syntax, header

    def process(self, inputs):
        pydicom = _pydicom()
        path = self._source_path()
        with path.open("rb", buffering=0) as stream:
            stamp = file_stamp(os.fstat(stream.fileno()))
            dataset, syntax, header = self._inspect(stream, path, pydicom.__version__)
            result = self._read_source(stream, dataset, syntax, header)
            if file_stamp(path.stat()) != stamp:
                raise ValidationError("DICOM file changed during acquisition", "path")
        return result

    def _read_source(self, stream, dataset, syntax, header):
        raise NotImplementedError


class DicomFrameSource(DicomFileSource):
    outputs = (*DicomFileSource.outputs, Port("frame", "data"))
    defaults = {
        "path": "", "path_base": "project", "frame_number": 1, "maximum_header_mib": 8,
    }
    parameter_ranges = {
        "frame_number": NumericRange(1, 2**31 - 1, whole=True),
        **DicomFileSource.parameter_ranges,
    }
    parameter_help = {
        **DicomFileSource.parameter_help,
        "frame_number": "One-based source frame for shared and per-frame metadata lookup.",
    }
    output_help = {
        **DicomFileSource.output_help,
        "frame": "Frame geometry and declared display or rescale values with tag provenance.",
    }

    def _read_source(self, stream, dataset, syntax, header):
        frame = _frame_info(dataset, int(self.parameters["frame_number"]))
        outputs = {"header": header, "frame": frame}
        return Result(
            outputs, payloads=self._read_pixels(stream, syntax, outputs),
            message=f"{header['filename']} · frame {frame['frame_number']}/{frame['frame_count']}",
        )

    def _read_pixels(self, stream, syntax, outputs):
        return {}


class InspectDicomHeader(DicomFrameSource):
    type_id, title = "input.pydicom_header", "Inspect DICOM header and frame"
    description = "Read selected DICOM image and frame attributes from a Part 10 file."
