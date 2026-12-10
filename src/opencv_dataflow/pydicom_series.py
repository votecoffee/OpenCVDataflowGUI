"""Read the declared members of a classic DICOM series onto a patient grid."""

import ntpath
import os
import stat
from collections.abc import Sequence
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
    _sample_options,
)
from .pydicom_headers import (
    _READ_TAGS,
    _frame_count,
    _frame_info,
    _pydicom,
    _read_header,
    _stored_samples,
)
from .pydicom_inventory import dicom_directory
from .pydicom_volume import _stack_grid
from .simpleitk_image import MedicalImage, check_allocation, sitk_module
from .tiff_page_access import file_stamp

_MAX_SLICES = 2048
_CLASSIC_DIMENSIONS = ("TemporalPositionIdentifier", "EchoNumbers")
_SERIES_TAGS = (*_READ_TAGS, *_CLASSIC_DIMENSIONS)
_MEMBER_UIDS = {
    "study_uid": "StudyInstanceUID", "series_uid": "SeriesInstanceUID",
    "sop_class_uid": "SOPClassUID", "sop_instance_uid": "SOPInstanceUID",
}


@dataclass
class _Slice:
    path: Path
    stamp: tuple
    syntax: str
    pixel_offset: int
    compressed_items: list[tuple[int, int]] | None
    reference_uid: str
    options: dict
    frame: dict


def _check_selection(selection, *, single_frame=True):
    if not isinstance(selection, dict) or selection.get("model") != "dicom_series_selection_v1":
        raise ValidationError("Connect Selected from Inventory DICOM image series", "selected")
    members = selection.get("members")
    study_uids = selection.get("study_uids")
    uid = selection.get("series_uid")
    if (
        selection.get("selectable") is not True or not uid
        or not isinstance(study_uids, list) or len(study_uids) != 1 or not study_uids[0]
    ):
        raise ValidationError("DICOM series selection needs one study and series", "selected")
    if not isinstance(members, list) or not 2 <= len(members) <= _MAX_SLICES:
        raise ValidationError("DICOM series requires 2 to 2,048 selected files", "selected")
    names, instances = set(), set()
    for member in members:
        if (
            not isinstance(member, dict)
            or member.get("series_uid") != uid or member.get("study_uid") != study_uids[0]
            or any(not isinstance(member.get(key), str) or not member[key] for key in _MEMBER_UIDS)
        ):
            raise ValidationError("DICOM selected member has a missing or mismatched identity", "selected")
        name = member.get("filename")
        if (
            not isinstance(name, str) or not name or name in (".", "..")
            or any(character in name for character in "/\\:\0")
            or ntpath.isreserved(name)
        ):
            raise ValidationError("DICOM member must be a filename within the configured folder", "selected")
        sop = member["sop_instance_uid"]
        key = os.path.normcase(name)
        if key in names or sop in instances:
            raise ValidationError("DICOM selection contains duplicate filenames or SOP Instance UIDs", "selected")
        names.add(key)
        instances.add(sop)
        if single_frame and member.get("frame_count") != 1:
            raise ValidationError("Stored DICOM series needs single-frame members", "selected")
    return members


def _regular_file_stamp(path):
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode) or (
        getattr(metadata, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValidationError("DICOM members must be regular files without links", "selected")
    return file_stamp(metadata)


def _member_options(dataset, member, path, syntax):
    for key, tag in _MEMBER_UIDS.items():
        value = dataset.get(tag)
        if value != member[key] or not value.is_valid:
            raise ValidationError(f"{path.name} does not match the selected DICOM identity", "selected")
    reference = dataset.get("FrameOfReferenceUID")
    if not reference or not reference.is_valid:
        raise ValidationError(f"{path.name} needs a valid Frame of Reference UID", "selected")
    if dataset.get("AnatomicalOrientationType", "BIPED") != "BIPED":
        raise ValidationError(f"{path.name} needs BIPED patient coordinates", "selected")
    options = _sample_options(_stored_samples(dataset), syntax)
    if member.get("size_xy") != [options["columns"], options["rows"]]:
        raise ValidationError(f"{path.name} does not match the inventoried dimensions", "selected")
    return options, str(reference)


def _read_slice(path, member, limit):
    stamp = _regular_file_stamp(path)
    with path.open("rb", buffering=0) as stream:
        if file_stamp(os.fstat(stream.fileno())) != stamp:
            raise ValidationError(f"{path.name} changed before DICOM header read", "selected")
        dataset, syntax = _read_header(stream, limit, tags=_SERIES_TAGS)
        pixel_offset = stream.tell()
        if _frame_count(dataset) != 1 or any(
            keyword in dataset for keyword in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence")
        ):
            raise ValidationError(f"{path.name} must be a classic single-frame DICOM image", "selected")
        if not supported_stack_syntax(syntax):
            raise ValidationError(
                "Unsupported transfer syntax for stored dicom series", "selected"
            )
        if str(syntax) != member.get("transfer_syntax_uid"):
            raise ValidationError(f"{path.name} does not match the inventoried transfer syntax", "selected")
        options, reference = _member_options(dataset, member, path, syntax)
        compressed_items = None
        if syntax.is_encapsulated:
            compressed_items, = index_compressed_frames(stream, syntax, options, 1)
    frame = _frame_info(dataset, 1)
    for key in _CLASSIC_DIMENSIONS:
        value = dataset.get(key)
        if value is not None and value != "":
            values = value if isinstance(value, Sequence) and not isinstance(value, str) else [value]
            frame["attributes"][key] = [int(item) for item in values]
            frame["provenance"][key] = "dataset"
    return _Slice(path, stamp, syntax, pixel_offset, compressed_items, str(reference), options, frame)


def _decode_slice(section, shape):
    with section.path.open("rb", buffering=0) as stream:
        if file_stamp(os.fstat(stream.fileno())) != section.stamp:
            raise ValidationError(f"{section.path.name} changed before DICOM pixel decoding", "selected")
        if section.compressed_items is None:
            stream.seek(section.pixel_offset)
            pixels = _native_pixels(stream, section.syntax, section.options, frame_count=1, index=0)
        else:
            pixels = read_compressed_frame(stream, section.syntax, section.compressed_items, section.options)
    return _checked_samples(pixels, shape, section.options)


class ReadStoredDicomSeries(Block):
    type_id, title = "input.pydicom_series", "Assemble a classic DICOM series"
    category, block_type, subtype = "Input", "Input", "Medical files"
    description = "Assemble monochrome samples or RGB components from a classic DICOM series."
    inputs = (Port("selected", "data"),)
    outputs = (Port("image", "sitk"), Port("info", "data"), Port("planes", "data"))
    defaults = {
        "directory": "", "path_base": "project", "maximum_header_mib": 2,
        "maximum_volume_mib": 64, "position_tolerance_mm": 0.01,
        "maximum_encoded_frame_mib": 32, "maximum_encoded_volume_mib": 128,
    }
    parameter_choices = {"path_base": ("project", "working_directory")}
    parameter_ranges = {
        "maximum_header_mib": NumericRange(1, 32, whole=True),
        "maximum_volume_mib": NumericRange(1, 128, whole=True),
        "position_tolerance_mm": NumericRange(1e-6, 1.0),
        "maximum_encoded_frame_mib": NumericRange(1, 64, whole=True),
        "maximum_encoded_volume_mib": NumericRange(1, 256, whole=True),
    }
    parameter_help = {
        "directory": "The same folder used by the upstream DICOM inventory.",
        "maximum_header_mib": "Maximum file offset reachable by the metadata parser for each member.",
        "maximum_volume_mib": "Maximum decoded byte count of the stack.",
        "position_tolerance_mm": "Maximum in-plane and slice-position error on the regular patient grid.",
        "maximum_encoded_frame_mib": "Maximum compressed byte count per compressed slice.",
        "maximum_encoded_volume_mib": "Maximum combined compressed byte count of the compressed slices.",
    }
    input_help = {"selected": "Selected series manifest from Inventory DICOM image series."}
    output_help = {
        "image": "SimpleITK volume of monochrome samples or RGB components on the LPS grid.",
        "info": "Study, series, frame of reference and physical grid.",
        "planes": "Source filename, SOP Instance UID and metadata for each output Z index.",
    }
    flow_primary = ("image",)
    preview_safe = False

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["directory"], str) or "\0" in p["directory"]:
            raise ValidationError("Enter a DICOM directory path", "directory")

    def _cancelled_result(self):
        return Result({port.name: NO_VALUE for port in self.outputs}, message="DICOM series assembly cancelled")

    def process(self, inputs):
        _pydicom()
        p = self.parameters
        members = _check_selection(inputs["selected"])
        directory = dicom_directory(p, self.project_dir)
        limit = int(p["maximum_header_mib"]) * 1024**2
        sections = []
        sop_class = members[0]["sop_class_uid"]
        for member in members:
            if self._cancelled():
                return self._cancelled_result()
            if member["sop_class_uid"] != sop_class:
                raise ValidationError("DICOM series contains mixed SOP classes", "selected")
            section = _read_slice(directory / member["filename"], member, limit)
            if sections and (
                section.reference_uid != sections[0].reference_uid
                or section.options != sections[0].options
            ):
                raise ValidationError(
                    "DICOM series contains mixed reference frames or stored sample layouts", "selected"
                )
            if sections and any(
                section.frame["attributes"].get(key) != sections[0].frame["attributes"].get(key)
                for key in _CLASSIC_DIMENSIONS
            ):
                raise ValidationError("DICOM series contains mixed temporal or echo indices", "selected")
            sections.append(section)

        check_encoded_stack_budget(
            (section.compressed_items for section in sections if section.compressed_items is not None), p,
        )
        count = len(sections)
        options = sections[0].options
        rows, cols = options["rows"], options["columns"]
        components = options["samples_per_pixel"]
        shape = _frame_shape(options)
        dtype = _sample_dtype(options)
        check_allocation([cols, rows, count], components, dtype.itemsize)
        if rows * cols * count * components * dtype.itemsize > int(p["maximum_volume_mib"]) * 1024**2:
            raise ValidationError("DICOM series exceeds Maximum volume MiB", "maximum_volume_mib")
        order, origin, spacing, direction = _stack_grid(
            {}, [section.frame["attributes"] for section in sections],
            [cols, rows], float(p["position_tolerance_mm"]),
        )

        sitk = sitk_module()
        pixels = np.empty((count, *shape), dtype=dtype)
        planes = []
        for z, source in enumerate(order):
            if self._cancelled():
                return self._cancelled_result()
            section = sections[source]
            pixels[z] = _decode_slice(section, shape)
            planes.append({
                **section.frame,
                "z_index": z,
                "filename": section.path.name,
                "sop_instance_uid": members[source]["sop_instance_uid"],
                "transfer_syntax_uid": str(section.syntax),
            })
        if self._cancelled():
            return self._cancelled_result()
        if any(_regular_file_stamp(section.path) != section.stamp for section in sections):
            raise ValidationError("DICOM series members changed during acquisition", "selected")

        native = sitk.GetImageFromArray(pixels, isVector=components > 1)
        native.SetOrigin(origin)
        native.SetSpacing(spacing)
        native.SetDirection(direction)
        info = {
            "model": "dicom_stored_series_v1",
            **_sample_domain(options, sections[0].syntax),
            "coordinate_system": "LPS",
            "study_uid": members[0]["study_uid"],
            "series_uid": members[0]["series_uid"],
            "frame_of_reference_uid": sections[0].reference_uid,
            "sop_class_uid": sop_class,
            "slice_count": count,
            "z_spacing_source": "ImagePositionPatient",
        }
        payload = {"medical_dicom_series": info}
        image = MedicalImage(native, payload)
        info["grid"] = image.describe()
        return Result(
            {"image": image, "info": info, "planes": planes},
            payloads={"image": payload},
            message=f"Read {count} DICOM slices",
        )
