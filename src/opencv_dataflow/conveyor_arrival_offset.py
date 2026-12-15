"""Apply independently qualified encoder offsets to estimated conveyor arrivals."""

from copy import deepcopy

from .calibration_revisions import digest as qualification_digest
from .capture_timing import recorded_json
from .conveyor_tracking import encoder_count
from .conveyor_witness import _capture_key
from .core import Block, Port, Result
from .hand_eye_timing_file import valid_timing_label
from .outcomes import failed_input
from .parameter_validation import ValidationError
from .payloads import NO_VALUE, ValuePacket, check_spatial
from .selection import region_size
from .tickets import validate_ticket


def _approved_qualification(document):
    if isinstance(document, dict) and "api_version" in document:
        if document.get("ok") is not True:
            raise ValidationError("Use a passing qualify-conveyor-offset response")
        document = document.get("data")
    if (
        not isinstance(document, dict)
        or document.get("model") != "conveyor_offset_qualification_v1"
    ):
        raise ValidationError("Use JSON from qualify-conveyor-offset")
    offset = encoder_count(document.get("approved_offset_counts"))
    if (
        document.get("passed") is not True
        or document.get("reasons") != []
        or type(offset) is not int
        or offset != document.get("candidate_offset_counts")
    ):
        raise ValidationError("Select a qualification with an approved whole-count offset")
    if document.get("direction") not in ("positive_to_negative", "negative_to_positive"):
        raise ValidationError("The offset qualification needs one crossing direction")

    minimum = document.get("minimum_pairs")
    maximum = document.get("maximum_residual_counts")
    if type(minimum) is not int or minimum < 2 or type(maximum) is not int or maximum < 0:
        raise ValidationError("The qualification needs its original pair and residual limits")
    sources, seen, runs, digests = set(), set(), set(), set()
    provenance = {"offset_counts": offset}
    for name in ("fit", "holdout"):
        cohort = document.get(name)
        if not isinstance(cohort, dict):
            raise ValidationError(f"The qualification has no {name} evidence")
        run_id, digest = cohort.get("run_id"), cohort.get("witness_sha256")
        pairs = cohort.get("pairs")
        if (
            not valid_timing_label(run_id)
            or run_id in runs
            or not valid_timing_label(digest)
            or digest in digests
            or not isinstance(pairs, list)
            or len(pairs) < minimum
            or len(pairs) != cohort.get("measurement_count")
            or len(pairs) != cohort.get("witness_count")
        ):
            raise ValidationError(f"The qualification needs complete independent {name} evidence")
        errors = []
        for pair in pairs:
            if not isinstance(pair, dict):
                raise ValidationError(f"The {name} evidence needs individual witness pairs")
            error, residual = pair.get("error_counts"), pair.get("residual_counts")
            if (
                type(error) is not int
                or type(residual) is not int
                or residual != error - offset
                or abs(residual) > maximum
            ):
                raise ValidationError(f"The {name} residuals do not support the approved offset")
            errors.append(abs(residual))
            source, kind, value = pair["capture"]
            key = _capture_key(
                {
                    "model": "flow_ticket_v1",
                    "source": source,
                    "kind": kind,
                    "value": value,
                    "session": "external",
                    "sequence": 1,
                }
            )
            if key in seen:
                raise ValidationError("Fit and holdout need distinct camera captures")
            seen.add(key)
            sources.add(source)
        if max(errors) != cohort.get("max_absolute_residual_counts"):
            raise ValidationError(f"The {name} residual summary disagrees with its pairs")
        runs.add(run_id)
        digests.add(digest)
        provenance[f"{name}_run_id"] = run_id
        provenance[f"{name}_witness_sha256"] = digest
    if len(sources) != 1:
        raise ValidationError("The qualification needs one camera source")
    provenance["qualification_sha256"] = qualification_digest(document)
    return document, offset, next(iter(sources)), provenance, seen


class ApplyConveyorOffset(Block):
    type_id, title = "calibration.apply_conveyor_offset", "Apply conveyor offset"
    category = block_type = "Calibration"
    subtype = "Grid and coordinates"
    description = "Apply a qualified count correction to arrivals on one inspection line."
    inputs = (
        Port("crossings", "data"),
        Port("qualification", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("arrivals", "data", required=False), Port("report", "data"))
    defaults = {"path": ""}
    parameter_help = {
        "path": "Project-relative qualification JSON file. Leave empty for the input."
    }
    input_help = {
        "crossings": "Original arrivals from Conveyor inspection line.",
        "qualification": "Passing report from qualify-conveyor-offset.",
    }
    output_help = {
        "arrivals": "Corrected arrival counts alongside original counts, positions and tickets.",
        "report": "Applied count correction and qualification provenance or a hold reason.",
    }
    project_path_parameters = ("path",)
    process_inputs_readonly = True
    payload_reference = "crossings"

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("Enter a qualification file path or leave it empty", "path")

    @staticmethod
    def _hold(reason, detail):
        return Result(
            {
                "arrivals": NO_VALUE,
                "report": {
                    "model": "conveyor_arrival_offset_report_v1",
                    "status": "held",
                    "reason": reason,
                    "detail": detail,
                },
            },
            passed=False,
            fail_reasons=[reason],
            message=detail,
        )

    def process(self, inputs):
        crossings = inputs["crossings"]
        if not isinstance(crossings, dict) or crossings.get("model") != "conveyor_crossings_v1":
            raise ValidationError("Connect the original conveyor_crossings_v1 output", "crossings")
        events = crossings.get("items")
        if (
            not isinstance(events, list)
            or not 1 <= len(events) <= 128
            or crossings.get("count") != len(events)
            or any(not isinstance(event, dict) for event in events)
        ):
            raise ValidationError("Use a nonempty crossing batch from Conveyor inspection line")
        payload = self.input_payloads["crossings"]
        if failed_input(ValuePacket(crossings, payload)):
            return self._hold("conveyor_offset_crossings_failed", "The crossing batch failed")

        qualification = inputs.get("qualification")
        try:
            if self.parameters["path"]:
                if "qualification" in inputs:
                    raise ValidationError("Choose one qualification input or file")
                qualification = recorded_json(self.parameters["path"], self.project_dir)
            elif failed_input(
                ValuePacket(qualification, self.input_payloads.get("qualification", {}))
            ):
                raise ValidationError("The qualification input failed")
            profile, offset, camera, provenance, _ = _approved_qualification(qualification)
        except (KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
            return self._hold("conveyor_offset_qualification_unavailable", str(exc))

        try:
            spatial = payload.get("spatial")
            size = region_size(
                {"model": "image_region_v1", "image_size": crossings.get("image_size")}
            )
            check_spatial(payload, size)
            if (
                not spatial
                or not spatial.get("root_id")
                or spatial != profile.get("spatial")
                or not crossings.get("line")
                or crossings["line"] != profile.get("line")
            ):
                raise ValidationError("The directed inspection line or camera frame differs")
            for event in events:
                capture = validate_ticket(event.get("source_capture_after"))
                if capture["source"] != camera or event.get("direction") != profile["direction"]:
                    raise ValidationError("The camera source or crossing direction differs")
        except (TypeError, ValueError, OverflowError) as exc:
            return self._hold("conveyor_offset_context_mismatch", str(exc))

        corrected, counts = [], []
        for event in events:
            count = encoder_count(event.get("crossing_encoder_count"))
            arrival = encoder_count(count + offset) if type(count) is int else None
            if type(arrival) is not int:
                return self._hold(
                    "conveyor_offset_count_invalid",
                    "The corrected arrival needs a valid whole count",
                )
            corrected.append({**deepcopy(event), "arrival_encoder_count": arrival})
            counts.append(
                {"track_id": event.get("track_id"), "crossing": count, "arrival": arrival}
            )
        return Result(
            {
                "arrivals": {
                    **deepcopy(crossings),
                    "model": "conveyor_arrivals_v1",
                    "items": corrected,
                    "qualification": provenance,
                },
                "report": {
                    "model": "conveyor_arrival_offset_report_v1",
                    "status": "applied",
                    "crossings_source": payload.get("outcome", {}).get("source", {}).get("id"),
                    "qualification": provenance,
                    "counts": counts,
                },
            },
            message=f"{len(corrected)} arrivals with a {offset:+d}-count correction",
        )
