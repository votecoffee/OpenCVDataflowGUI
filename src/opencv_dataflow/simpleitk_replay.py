"""Read recorded medical images and paired labels as one ticket per case."""

import copy
import json
from pathlib import Path

from .core import Port, Result
from .diagnostics import bounded_text
from .parameter_validation import ValidationError
from .payloads import NO_VALUE
from .replay import ReplaySource
from .simpleitk_image import MedicalImage, sitk_module
from .simpleitk_planes import validate_review_labels
from .simpleitk_sidecars import medical_file_reader, medical_file_suffix, read_medical_pair

_MEMBERS = ("image", "labels", "reference", "reference_labels")
_MAX_MANIFEST_BYTES = 1024 * 1024
_MAX_CASES = 4096


def _unique_fields(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"Duplicate medical case field: {name}")
        fields[name] = value
    return fields


def read_cases(path):
    with path.open("rb") as stream:
        data = stream.read(_MAX_MANIFEST_BYTES + 1)
    if len(data) > _MAX_MANIFEST_BYTES:
        raise ValidationError("Medical case manifest exceeds 1 MiB", "path")
    manifest = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique_fields)
    if (
        not isinstance(manifest, dict)
        or manifest.keys() != {"version", "cases"}
        or type(manifest["version"]) is not int
        or manifest["version"] != 1
        or not isinstance(manifest["cases"], list)
        or not 1 <= len(manifest["cases"]) <= _MAX_CASES
    ):
        raise ValidationError("Use a version 1 manifest with 1–4096 medical cases", "path")
    cases = []
    for number, row in enumerate(manifest["cases"], 1):
        if (
            not isinstance(row, dict)
            or not row.keys() <= {*_MEMBERS, "ticket"}
            or "image" not in row
            or ("reference_labels" in row and "reference" not in row)
        ):
            raise ValidationError(
                f"Case {number} needs image; reference_labels also needs reference", "path"
            )
        ticket = row.get("ticket")
        if "ticket" in row and (
            not isinstance(ticket, str) or not ticket.strip() or len(ticket) > 1024
        ):
            raise ValidationError(f"Case {number} ticket must be 1–1024 characters", "path")
        files = {}
        for member in _MEMBERS:
            if member not in row:
                continue
            filename = row[member]
            if not isinstance(filename, str) or not filename.strip() or "\0" in filename:
                raise ValidationError(f"Case {number} {member} needs a file path", "path")
            file = path.parent / filename
            try:
                medical_file_suffix(file)
            except ValidationError as exc:
                raise ValidationError(f"Case {number} {member}: {exc}", "path") from exc
            files[member] = file
        cases.append((files, ticket or files["image"].name))
    return cases


class ReadMedicalCases(ReplaySource):
    type_id, title = "input.simpleitk_cases", "Replay medical cases"
    category, block_type, subtype = "SimpleITK", "Input", "I/O"
    description = "Replay each medical image, paired labels and reference on one ticket."
    outputs = (
        *(Port(name, "sitk", required=name == "image") for name in _MEMBERS),
        Port("info", "data"),
    )
    defaults = {
        "path": "",
        "path_base": "project",
        "repeat": "stop",
        "filename_ticket": True,
        "metadata_sidecar": "ignore",
    }
    parameter_choices = {
        "path_base": ("project", "working_directory"),
        "repeat": ("stop", "loop"),
        "metadata_sidecar": ("ignore", "require"),
    }
    parameter_help = {
        "path": "Version 1 JSON case manifest. Relative member paths resolve next to the manifest.",
        "repeat": "Stop at the last case or loop. Reset flow state to reload the manifest.",
        "filename_ticket": "Use the manifest ticket or image filename in automatic number mode.",
        "metadata_sidecar": "Require a matching .sitk.json for each supplied image or label.",
    }
    output_help = {
        "image": "Native medical image for the current row.",
        "labels": "Optional integer label image on the image grid.",
        "reference": "Optional native reference image. It can have a different physical grid.",
        "reference_labels": "Optional integer label image on the reference grid.",
        "info": "Case number, file names, image metadata, and any failed member.",
    }
    preview_safe = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str) or "\0" in p["path"]:
            raise ValidationError("Enter a medical case manifest path", "path")
        if type(p["filename_ticket"]) is not bool:
            raise ValidationError("Filename ticket must be a checkbox value", "filename_ticket")

    def reset_runtime(self):
        self._sequence = {"signature": None, "cases": [], "cursor": 0, "finished": False}

    def snapshot_runtime(self):
        return copy.deepcopy(self._sequence)

    def restore_runtime(self, snapshot):
        self._sequence = copy.deepcopy(snapshot)

    def copy_runtime_from(self, other):
        self.restore_runtime(other.snapshot_runtime())

    @property
    def exhausted(self):
        return self.finite_source and self._sequence["finished"]

    def issue_source_ticket(self):
        p = self.parameters
        signature = (p["path"], p["path_base"], p["repeat"], self.project_dir)
        if signature != self._sequence["signature"]:
            self.reset_runtime()
            state = self._sequence
            state.update(signature=signature, finished=True)
            if not p["path"].strip():
                raise ValidationError("Choose a medical case manifest", "path")
            path = Path(p["path"])
            if p["path_base"] == "project" and not path.is_absolute():
                if self.project_dir is None:
                    raise ValidationError("Save or open the project to use a relative manifest")
                path = self.project_dir / path
            sitk_module()
            state.update(cases=read_cases(path.absolute()), finished=False)
        state = self._sequence
        if state["finished"]:
            return None
        index = state["cursor"] % len(state["cases"])
        try:
            ticket = super().issue_source_ticket()
        except ValueError:
            state["finished"] = True
            raise
        state["cursor"] = index + 1
        files, case_ticket = state["cases"][index]
        state["selected"] = files["image"]
        state["finished"] = self.finite_source and state["cursor"] == len(state["cases"])
        if p["filename_ticket"] and self.ticket_settings["mode"] == "auto_number":
            ticket.update(
                kind="string",
                value=case_ticket,
                session=f"{ticket['session']}:file:{ticket['sequence']}",
            )
        return ticket

    def process(self, inputs):
        outputs = dict.fromkeys((*_MEMBERS, "info"), NO_VALUE)
        if self._source_ticket is None:
            return Result(outputs, message="Medical case replay complete")

        number = self._sequence["cursor"]
        cases = self._sequence["cases"]
        files, _ = cases[number - 1]
        info = {
            "case_number": number,
            "case_count": len(cases),
            "filename": files["image"].name,
            "files": {name: str(path) for name, path in files.items()},
        }
        loaded, receipts = {}, {}
        sitk = sitk_module()
        for member, path in files.items():
            try:
                if self.parameters["metadata_sidecar"] == "require":
                    native, receipts[member] = read_medical_pair(sitk, path)
                else:
                    native = medical_file_reader(sitk, path).Execute()
                if member in ("labels", "reference_labels"):
                    target = "image" if member == "labels" else "reference"
                    validate_review_labels(native, loaded[target].image)
                loaded[member] = MedicalImage(native)
            except (OSError, RuntimeError, ValueError) as exc:
                message = f"Case {number} {member}: {bounded_text(exc, 400)}"
                self.logger.exception("Unable to load medical case %s member %s", number, member)
                outputs["info"] = dict(info, failed_member=member, error=message)
                return Result(
                    outputs,
                    passed=False,
                    fail_reasons=[{"code": "medical_case_unreadable", "message": message}],
                    message=message,
                )
        outputs.update(loaded)
        outputs["info"] = dict(
            info, images={name: value.describe() for name, value in loaded.items()}
        )
        if receipts:
            outputs["info"]["sidecars"] = receipts
        return Result(outputs, message=f"Case {number}/{len(cases)} · {info['filename']}")
