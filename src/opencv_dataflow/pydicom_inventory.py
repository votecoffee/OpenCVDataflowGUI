"""Inventory local Part 10 DICOM image instances without decoding pixels."""

import os
import re
import stat
import struct
from collections import Counter, defaultdict
from pathlib import Path

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .pydicom_headers import _frame_count, _pydicom, _read_header
from .tiff_page_access import file_stamp

_INVENTORY_TAGS = (
    "StudyInstanceUID", "SeriesInstanceUID", "SOPClassUID", "SOPInstanceUID",
    "Modality", "Rows", "Columns", "NumberOfFrames", "ConcatenationUID",
)
_MAX_REJECTION_DETAILS = 32
_UID = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))*")


def optional_uid(value):
    return isinstance(value, str) and (not value or (len(value) <= 64 and bool(_UID.fullmatch(value))))


def dicom_directory(parameters, project_dir):
    if not parameters["directory"].strip():
        raise ValidationError("Choose a DICOM directory", "directory")
    directory = Path(parameters["directory"])
    if not directory.is_absolute() and parameters["path_base"] == "project":
        if project_dir is None:
            raise ValidationError(
                "Save or open the project to use a relative DICOM folder", "directory"
            )
        directory = project_dir / directory
    if not directory.is_dir():
        raise ValidationError("Choose an existing DICOM directory", "directory")
    return directory


def _instance(path, limit):
    with path.open("rb", buffering=0) as stream:
        stamp = file_stamp(os.fstat(stream.fileno()))
        if stream.read(132)[128:] != b"DICM":
            return None
        stream.seek(0)
        dataset, syntax = _read_header(stream, limit, tags=_INVENTORY_TAGS)
        if file_stamp(path.lstat()) != stamp:
            raise ValidationError("File changed during inventory", "directory")

    rows, cols = int(dataset.get("Rows") or 0), int(dataset.get("Columns") or 0)
    if rows <= 0 or cols <= 0:
        raise ValidationError("No positive image dimensions", "directory")
    study, series = dataset.get("StudyInstanceUID"), dataset.get("SeriesInstanceUID")
    if not (study and study.is_valid and series and series.is_valid):
        raise ValidationError("Missing or invalid study or series UID", "directory")
    row = {
        "filename": path.name,
        "study_uid": str(study),
        "series_uid": str(series),
        "sop_instance_uid": str(dataset.SOPInstanceUID),
        "sop_class_uid": str(dataset.SOPClassUID),
        "transfer_syntax_uid": str(syntax),
        "modality": str(dataset.get("Modality") or ""),
        "size_xy": [cols, rows],
        "frame_count": _frame_count(dataset),
    }
    uid = dataset.get("ConcatenationUID")
    if uid:
        if not uid.is_valid:
            raise ValidationError("Invalid DICOM Concatenation UID", "directory")
        row["concatenation_uid"] = str(uid)
    return row


def _series_summary(uid, members, instance_counts):
    studies = sorted({row["study_uid"] for row in members})
    repeated = sorted({
        row["sop_instance_uid"] for row in members
        if instance_counts[row["sop_instance_uid"]] > 1
    })
    return {
        "series_uid": uid,
        "study_uids": studies,
        "modalities": sorted({row["modality"] for row in members if row["modality"]}),
        "instance_count": len(members),
        "frame_count": sum(row["frame_count"] for row in members),
        "multi_frame_instances": sum(row["frame_count"] > 1 for row in members),
        "concatenation_uids": sorted({row["concatenation_uid"] for row in members if "concatenation_uid" in row}),
        "repeated_sop_instance_uids": repeated,
        "selectable": len(studies) == 1 and not repeated,
    }


class InventoryDicomSeries(Block):
    type_id, title = "input.pydicom_inventory", "Inventory DICOM image series"
    category, block_type, subtype = "Input", "Input", "Medical files"
    description = "List image series in a local Part 10 directory and optionally select one by UID."
    outputs = (
        Port("catalog", "data"), Port("series_uid", "data", required=False),
        Port("selected", "data", required=False),
    )
    defaults = {
        "directory": "", "path_base": "project", "series_uid": "",
        "maximum_entries": 2048, "maximum_header_mib": 2,
    }
    parameter_choices = {"path_base": ("project", "working_directory")}
    parameter_ranges = {
        "maximum_entries": NumericRange(1, 4096, whole=True),
        "maximum_header_mib": NumericRange(1, 32, whole=True),
    }
    parameter_help = {
        "directory": "Folder of local Part 10 files. Searches this folder only, regardless of extension.",
        "series_uid": "Copy a Series Instance UID from Catalog. A blank value lists only.",
        "maximum_entries": "Maximum directory entries visited, including ignored entries.",
        "maximum_header_mib": "Maximum file offset reachable by the metadata parser for each file.",
    }
    output_help = {
        "catalog": "Series IDs, declared image and frame counts, conflicts, and scan diagnostics.",
        "series_uid": "Emitted when the configured series exists and its identities are unambiguous.",
        "selected": "Selected series and its member filenames in filename order.",
    }
    flow_primary = ("catalog",)
    preview_safe = False

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["directory"], str) or "\0" in p["directory"]:
            raise ValidationError("Enter a DICOM directory path", "directory")
        uid = p["series_uid"]
        if not optional_uid(uid):
            raise ValidationError("Enter a DICOM Series Instance UID", "series_uid")

    def _cancelled_result(self):
        return Result(
            {port.name: NO_VALUE for port in self.outputs},
            message="DICOM inventory cancelled",
        )

    def process(self, inputs):
        pydicom = _pydicom()
        p = self.parameters
        directory = dicom_directory(p, self.project_dir)
        maximum_entries = int(p["maximum_entries"])
        limit = int(p["maximum_header_mib"]) * 1024**2
        counts = Counter(entries=0, skipped=0, non_dicom=0, rejected=0, image_instances=0)
        rejected = []
        groups = defaultdict(list)

        with os.scandir(directory) as iterator:
            entries = []
            for entry in iterator:
                if self._cancelled():
                    return self._cancelled_result()
                if len(entries) >= maximum_entries:
                    raise ValidationError("DICOM folder exceeds Maximum entries", "maximum_entries")
                entries.append(entry)
        counts["entries"] = len(entries)
        for entry in sorted(entries, key=lambda item: item.name):
            if self._cancelled():
                return self._cancelled_result()
            try:
                meta = entry.stat(follow_symlinks=False)
                if not stat.S_ISREG(meta.st_mode) or (
                    getattr(meta, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                ):
                    counts["skipped"] += 1
                    continue
                row = _instance(directory / entry.name, limit)
            except (
                OSError, ValueError, EOFError, TypeError, AttributeError, KeyError,
                RecursionError, struct.error, pydicom.errors.InvalidDicomError,
            ) as exc:
                counts["rejected"] += 1
                if len(rejected) < _MAX_REJECTION_DETAILS:
                    reason = str(exc) if isinstance(exc, ValidationError) else "Unreadable DICOM header"
                    rejected.append({"filename": entry.name, "reason": reason})
                continue
            if row is None:
                counts["non_dicom"] += 1
                continue
            counts["image_instances"] += 1
            groups[row["series_uid"]].append(row)

        instance_counts = Counter(row["sop_instance_uid"] for rows in groups.values() for row in rows)
        summaries = {uid: _series_summary(uid, groups[uid], instance_counts) for uid in sorted(groups)}
        catalog = {
            "model": "dicom_series_catalog_v1",
            "backend": {"name": "pydicom", "version": pydicom.__version__},
            "series": list(summaries.values()),
            "counts": dict(counts),
            "rejected_examples": rejected,
        }
        outputs = {"catalog": catalog, "series_uid": NO_VALUE, "selected": NO_VALUE}
        uid = p["series_uid"]
        if not summaries:
            code, message = "dicom_inventory_empty", "No DICOM image series found"
        elif not uid:
            return Result(outputs, message=f"Found {len(summaries)} DICOM image series")
        elif uid not in summaries:
            code, message = "dicom_series_not_found", "Selected DICOM series UID was not found"
        elif not summaries[uid]["selectable"]:
            code, message = "dicom_series_identity_conflict", "Selected series has conflicting identities"
        else:
            outputs.update({
                "series_uid": uid,
                "selected": {
                    "model": "dicom_series_selection_v1", **summaries[uid], "members": groups[uid],
                },
            })
            return Result(outputs, message=f"Selected {len(groups[uid])} DICOM image instances")
        return Result(
            outputs, passed=False, message=message,
            fail_reasons=[{"code": code, "message": message}],
        )
