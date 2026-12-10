"""Assemble a complete Enhanced DICOM concatenation on its patient grid."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .pydicom_compressed import (
    check_encoded_stack_budget,
    index_compressed_frames,
    read_compressed_frame,
    supported_stack_syntax,
)
from .pydicom_frame import (
    _checked_samples,
    _frame_shape,
    _native_pixels,
    _sample_domain,
    _sample_dtype,
)
from .pydicom_headers import _READ_TAGS, _frame_count, _frame_info, _pydicom, _read_header
from .pydicom_inventory import dicom_directory, optional_uid
from .pydicom_series import _check_selection, _member_options, _regular_file_stamp
from .pydicom_volume import _stack_grid, _validate_dimensions
from .simpleitk_image import MedicalImage, check_allocation, sitk_module
from .tiff_page_access import file_stamp

_MAX_FRAMES = 2048
_TOTAL_FRAMES = 0x00209168
_PART_TAGS = (
    *_READ_TAGS, "ConcatenationUID", "SOPInstanceUIDOfConcatenationSource",
    "InConcatenationNumber", "InConcatenationTotalNumber", "ConcatenationFrameOffsetNumber",
    _TOTAL_FRAMES,
)


@dataclass
class _Part:
    path: Path
    stamp: tuple
    syntax: str
    pixel_offset: int
    compressed_frames: list
    number: int
    total: int | None
    total_frames: int | None
    offset: int
    instance_uid: str
    source_uid: str
    reference_uid: str
    options: dict
    frames: list


def _choose_members(selection, requested_uid):
    members = _check_selection(selection, single_frame=False)
    uids = set()
    for member in members:
        candidate = member.get("concatenation_uid", "")
        if not optional_uid(candidate):
            raise ValidationError("Invalid Concatenation UID in the selected manifest", "selected")
        if candidate:
            uids.add(candidate)
    if not requested_uid and len(uids) != 1:
        raise ValidationError("Choose one Concatenation UID from the selected DICOM series", "concatenation_uid")
    uid = requested_uid or next(iter(uids))
    selected = [row for row in members if row.get("concatenation_uid") == uid]
    if len(selected) < 2:
        raise ValidationError("The DICOM concatenation needs at least two selected parts", "selected")
    if any(type(member.get("frame_count")) is not int or member["frame_count"] < 1 for member in selected):
        raise ValidationError("DICOM concatenation needs positive frame counts", "selected")
    count = sum(member["frame_count"] for member in selected)
    if count > _MAX_FRAMES:
        raise ValidationError("DICOM concatenation exceeds 2,048 frames", "selected")
    return uid, selected, count


def _declared_frames(dataset, syntax):
    declared = dataset.get_item(_TOTAL_FRAMES, keep_deferred=True)
    if declared is None:
        return None
    value = declared.value
    if declared.VR in (None, "UN", "UL") and isinstance(value, bytes) and len(value) == 4:
        # Read the raw UL value even when the pydicom dictionary predates this tag.
        value = int.from_bytes(value, "little" if syntax.is_little_endian else "big")
    if type(value) is not int or value < 1:
        raise ValidationError("Invalid total frame count declared by the concatenation", "selected")
    return value


def _read_part(path, member, uid, limit):
    stamp = _regular_file_stamp(path)
    with path.open("rb", buffering=0) as stream:
        if file_stamp(os.fstat(stream.fileno())) != stamp:
            raise ValidationError(f"{path.name} changed before DICOM header read", "selected")
        dataset, syntax = _read_header(stream, limit, tags=_PART_TAGS)
        pixel_offset = stream.tell()
        if not supported_stack_syntax(syntax):
            raise ValidationError(
                "Unsupported transfer syntax for dicom concatenation", "selected"
            )
        if str(syntax) != member.get("transfer_syntax_uid") or dataset.get("ConcatenationUID") != uid:
            raise ValidationError(f"{path.name} does not match the selected concatenation or transfer syntax", "selected")
        source = dataset.get("SOPInstanceUIDOfConcatenationSource")
        if not source or not source.is_valid:
            raise ValidationError(f"{path.name} needs a valid concatenation source SOP Instance UID", "selected")
        count = _frame_count(dataset)
        frame_groups = dataset.get("PerFrameFunctionalGroupsSequence")
        if count != member["frame_count"] or frame_groups is None or len(frame_groups) != count:
            raise ValidationError(f"{path.name} needs the inventoried number of Enhanced frame groups", "selected")
        number = dataset.get("InConcatenationNumber")
        offset = dataset.get("ConcatenationFrameOffsetNumber")
        total = dataset.get("InConcatenationTotalNumber")
        total_frames = _declared_frames(dataset, syntax)
        shared = dataset.get("SharedFunctionalGroupsSequence")
        if shared is None or len(shared) != 1:
            raise ValidationError(f"{path.name} needs one Shared Functional Groups item", "selected")
        if number is None or number < 1 or offset is None or offset < 0 or (total is not None and total < 2):
            raise ValidationError(f"{path.name} has invalid concatenation numbering or offset", "selected")
        options, reference = _member_options(dataset, member, path, syntax)
        items = []
        if syntax.is_encapsulated:
            items = index_compressed_frames(stream, syntax, options, count)
    common = (shared, dataset.get("DimensionIndexSequence"), dataset.get("InstanceNumber"))
    part = _Part(
        path, stamp, syntax, pixel_offset, items, int(number), total, total_frames, int(offset),
        member["sop_instance_uid"], str(source), reference, options,
        [_frame_info(dataset, n) for n in range(1, count + 1)],
    )
    return part, common


def _check_parts(parts, expected, frame_count):
    totals = {part.total for part in parts if part.total is not None}
    declared_frames = {part.total_frames for part in parts if part.total_frames is not None}
    if expected:
        totals.add(expected)
    if not totals and not declared_frames:
        raise ValidationError("Set Expected parts when the files omit concatenation totals", "expected_parts")
    if totals and totals != {len(parts)}:
        raise ValidationError("DICOM concatenation part totals disagree or the selection is incomplete", "selected")
    if declared_frames and declared_frames != {frame_count}:
        raise ValidationError("DICOM concatenation frame totals disagree or the selection is incomplete", "selected")
    parts.sort(key=lambda part: part.number)
    first = parts[0]
    offset = 0
    for number, part in enumerate(parts, start=1):
        if part.number != number or part.offset != offset:
            raise ValidationError("DICOM concatenation contains missing, duplicate or overlapping parts", "selected")
        if (
            part.source_uid != first.source_uid or part.reference_uid != first.reference_uid
            or part.options != first.options
        ):
            raise ValidationError(
                "DICOM concatenation contains mixed source identities or sample layouts", "selected"
            )
        offset += len(part.frames)


def _write_part(part, volume, destinations, cancelled):
    options = part.options
    shape = _frame_shape(options)
    count = len(part.frames)
    with part.path.open("rb", buffering=0) as stream:
        if file_stamp(os.fstat(stream.fileno())) != part.stamp:
            raise ValidationError(f"{part.path.name} changed before DICOM pixel decoding", "selected")
        if part.compressed_frames:
            for items, destination in zip(part.compressed_frames, destinations, strict=True):
                if cancelled():
                    return False
                volume[destination] = _checked_samples(
                    read_compressed_frame(stream, part.syntax, items, options), shape, options,
                )
        else:
            stream.seek(part.pixel_offset)
            pixels = _native_pixels(stream, part.syntax, options, count)
            if count == 1:
                pixels = pixels[np.newaxis, ...]
            volume[destinations] = _checked_samples(pixels, (count, *shape), options)
    return True


class ReadDicomConcatenation(Block):
    type_id, title = "input.pydicom_concatenation", "Assemble an Enhanced DICOM concatenation"
    category, block_type, subtype = "Input", "Input", "Medical files"
    description = "Reassemble monochrome samples or RGB components from Enhanced DICOM parts."
    inputs = (Port("selected", "data"),)
    outputs = (Port("image", "sitk"), Port("info", "data"), Port("planes", "data"))
    defaults = {
        "directory": "", "path_base": "project", "concatenation_uid": "", "expected_parts": 0,
        "maximum_header_mib": 8, "maximum_volume_mib": 64, "position_tolerance_mm": 0.01,
        "maximum_encoded_frame_mib": 32, "maximum_encoded_volume_mib": 128,
    }
    parameter_choices = {"path_base": ("project", "working_directory")}
    parameter_ranges = {
        "expected_parts": NumericRange(2, 2048, whole=True, zero_allowed=True),
        "maximum_header_mib": NumericRange(1, 32, whole=True),
        "maximum_volume_mib": NumericRange(1, 128, whole=True),
        "position_tolerance_mm": NumericRange(1e-6, 1.0),
        "maximum_encoded_frame_mib": NumericRange(1, 64, whole=True),
        "maximum_encoded_volume_mib": NumericRange(1, 256, whole=True),
    }
    parameter_help = {
        "directory": "The same folder used by the upstream DICOM inventory.",
        "concatenation_uid": "Choose a Concatenation UID if the selected series contains several.",
        "expected_parts": "Use 0 for declared totals. Supply the known part count if no total is declared.",
        "maximum_header_mib": "Maximum metadata offset per selected file.",
        "maximum_volume_mib": "Maximum decoded byte count of the complete stack.",
        "position_tolerance_mm": "Maximum error on the regular patient grid.",
        "maximum_encoded_frame_mib": "Maximum compressed byte count per compressed frame.",
        "maximum_encoded_volume_mib": "Maximum combined compressed payload of all compressed parts.",
    }
    input_help = {"selected": "Selected series manifest from Inventory DICOM image series."}
    output_help = {
        "image": "SimpleITK volume of monochrome samples or RGB components on the LPS grid.",
        "info": "Study, series, concatenation and source SOP identifiers and physical geometry.",
        "planes": "Output Z index, source file and part, local frame and concatenation frame number.",
    }
    flow_primary = ("image",)
    preview_safe = False

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["directory"], str) or "\0" in p["directory"]:
            raise ValidationError("Enter a DICOM directory path", "directory")
        if not optional_uid(p["concatenation_uid"]):
            raise ValidationError("Enter a DICOM Concatenation UID", "concatenation_uid")

    def _cancelled_result(self):
        return Result({port.name: NO_VALUE for port in self.outputs}, message="DICOM concatenation cancelled")

    def process(self, inputs):
        _pydicom()
        p = self.parameters
        uid, members, count = _choose_members(inputs["selected"], p["concatenation_uid"])
        directory = dicom_directory(p, self.project_dir)
        limit = int(p["maximum_header_mib"]) * 1024**2
        sop_class = members[0]["sop_class_uid"]
        parts = []
        common = None
        for member in members:
            if self._cancelled():
                return self._cancelled_result()
            if member["sop_class_uid"] != sop_class:
                raise ValidationError("DICOM concatenation contains mixed SOP classes", "selected")
            part, part_common = _read_part(directory / member["filename"], member, uid, limit)
            if common is None:
                common = part_common
            elif part_common != common:
                raise ValidationError(
                    "DICOM concatenation has inconsistent shared groups, dimensions or instance number",
                    "selected",
                )
            parts.append(part)
        _check_parts(parts, int(p["expected_parts"]), count)
        check_encoded_stack_budget((frame for part in parts for frame in part.compressed_frames), p)

        first = parts[0]
        options = first.options
        rows, cols = options["rows"], options["columns"]
        components = options["samples_per_pixel"]
        dtype = _sample_dtype(options)
        check_allocation([cols, rows, count], components, dtype.itemsize)
        if rows * cols * count * components * dtype.itemsize > int(p["maximum_volume_mib"]) * 1024**2:
            raise ValidationError("DICOM concatenation exceeds Maximum volume MiB", "maximum_volume_mib")
        frames = [
            {
                **frame, "filename": part.path.name, "sop_instance_uid": part.instance_uid,
                "concatenation_part": part.number, "transfer_syntax_uid": str(part.syntax),
                "concatenation_frame_number": part.offset + frame["frame_number"],
            }
            for part in parts for frame in part.frames
        ]
        attributes = [frame["attributes"] for frame in frames]
        _validate_dimensions(common[1], attributes)
        order, origin, spacing, direction = _stack_grid(
            {}, attributes, [cols, rows], float(p["position_tolerance_mm"]),
        )
        sitk = sitk_module()
        pixels = np.empty((count, *_frame_shape(options)), dtype=dtype)
        destinations = np.argsort(order)
        for part in parts:
            indices = destinations[part.offset:part.offset + len(part.frames)]
            if self._cancelled() or not _write_part(part, pixels, indices, self._cancelled):
                return self._cancelled_result()
        if self._cancelled():
            return self._cancelled_result()
        if any(_regular_file_stamp(part.path) != part.stamp for part in parts):
            raise ValidationError("DICOM concatenation parts changed during acquisition", "selected")

        native = sitk.GetImageFromArray(pixels, isVector=components > 1)
        native.SetOrigin(origin)
        native.SetSpacing(spacing)
        native.SetDirection(direction)
        info = {
            "model": "dicom_concatenation_volume_v1",
            **_sample_domain(options, first.syntax),
            "coordinate_system": "LPS",
            "study_uid": members[0]["study_uid"],
            "series_uid": members[0]["series_uid"],
            "sop_class_uid": sop_class,
            "frame_of_reference_uid": first.reference_uid,
            "concatenation_uid": uid,
            "concatenation_source_sop_instance_uid": first.source_uid,
            "part_count": len(parts),
            "frame_count": count,
            "z_spacing_source": "ImagePositionPatient",
        }
        payload = {"medical_dicom_volume": info}
        image = MedicalImage(native, payload)
        info["grid"] = image.describe()
        planes = [{"z_index": z, **frames[source]} for z, source in enumerate(order)]
        return Result(
            {"image": image, "info": info, "planes": planes}, payloads={"image": payload},
            message=f"Assembled {count} frames from {len(parts)} DICOM parts",
        )
