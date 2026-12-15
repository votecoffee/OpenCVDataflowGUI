"""Associate measured target poses with the acquisition clock by capture ticket."""

import json
from pathlib import Path

from .core import Block, Port, Result
from .hand_eye_time import _stamps
from .outcomes import failed_input
from .parameter_validation import ValidationError
from .payloads import NO_VALUE, FlowGroup


def _identifier(value):
    return isinstance(value, str) and 1 <= len(value) <= 128 and value.strip() == value


def _manifest_rows(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema") != "hand_eye_motion_manifest_v1":
        raise ValidationError("Expected a hand_eye_motion_manifest_v1 manifest")
    run_id = manifest.get("run_id")
    if not _identifier(run_id) or not _identifier(manifest.get("clock_domain")):
        raise ValidationError("Declare a run ID and a common clock domain")
    track, observations = manifest.get("robot_track"), manifest.get("observations")
    if not isinstance(track, list) or not 3 <= len(track) <= 10000:
        raise ValidationError("Record 3–10000 robot poses")
    if not isinstance(observations, list) or not 5 <= len(observations) <= 64:
        raise ValidationError("Declare 5–64 image observations")
    _stamps(track, "Robot track")
    _stamps(observations, "Image observations")
    if any(row.get("run_id") != run_id for row in track):
        raise ValidationError("Every robot record must belong to the declared run")
    ids = [row.get("id") for row in observations]
    if any(not _identifier(item) for item in ids) or len(set(ids)) != len(ids):
        raise ValidationError("Use unique image IDs of 1–128 characters")
    roles = [row.get("role") for row in observations]
    if any(role not in ("train", "held_out") for role in roles):
        raise ValidationError("Assign each image to train or held_out")
    if roles.count("train") < 4 or "held_out" not in roles:
        raise ValidationError("Declare at least four training and one held-out images")
    return observations


class AssembleHandEyeMotion(Block):
    """Use one accepted board pose per capture in the accompanying timing manifest."""

    type_id = "calibration.assemble_hand_eye_motion"
    title = "Assemble timed hand–eye observations"
    category = "Calibration"
    block_type, subtype = "Calibration", "Robot coordinates"
    inputs = (
        Port("poses", "any"),
        Port("manifest", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("motion", "data", required=False), Port("report", "data"))
    defaults = {"path": ""}
    parameter_help = {"path": "Optional project-relative hand_eye_motion_manifest_v1 JSON file."}
    input_help = {
        "poses": "Batch of board poses carrying string capture tickets from one source.",
        "manifest": "Robot track, recorded image stamps and train/held-out assignments.",
    }
    output_help = {
        "motion": "Complete hand_eye_motion_v1 set in capture timestamp order.",
        "report": "Matched, missing, unknown, duplicated and rejected capture diagnostics.",
    }
    project_path_parameters = ("path",)
    process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("Enter a JSON path or leave it empty", "path")

    def _read_manifest(self, inputs):
        path = self.parameters["path"]
        if not path:
            return inputs.get("manifest")
        if "manifest" in inputs:
            raise ValidationError("Supply one manifest input or one manifest file")
        path = Path(path)
        if not path.is_absolute():
            if self.project_dir is None:
                raise ValidationError("Save the project before using a relative manifest path")
            path = self.project_dir / path
        limit = 8 * 1024 * 1024
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValidationError("Timing manifest exceeds 8 MiB")
        return json.loads(raw)

    def process(self, inputs):
        group = inputs["poses"]
        if not isinstance(group, FlowGroup):
            raise ValidationError("Connect a batch of ticketed board poses")
        manifest = self._read_manifest(inputs)
        observations = _manifest_rows(manifest)
        expected = {row["id"] for row in observations}
        poses, seen, sources = {}, set(), set()
        unknown, duplicates, rejected, unticketed = set(), set(), set(), 0
        for packet in group.items:
            ticket = packet.payload.get("ticket", {})
            if ticket.get("kind") != "string":
                unticketed += 1
                continue
            capture_id = ticket["value"]
            sources.add(ticket["source"])
            if capture_id in seen:
                duplicates.add(capture_id)
            seen.add(capture_id)
            if capture_id not in expected:
                unknown.add(capture_id)
                continue
            pose = packet.value
            if (
                not isinstance(pose, dict)
                or pose.get("model") != "pose_3d_v1"
                or failed_input(packet)
            ):
                rejected.add(capture_id)
            else:
                poses[capture_id] = pose

        missing = expected - seen
        mixed_sources = len(sources) > 1
        accepted = not (missing or unknown or duplicates or rejected or unticketed or mixed_sources)
        report = {
            "model": "hand_eye_motion_assembly_report_v1",
            "run_id": manifest["run_id"],
            "expected_count": len(expected),
            "received_count": len(group.items),
            "matched_count": len(poses.keys() - rejected - duplicates),
            "missing_ids": sorted(missing),
            "unknown_ids": sorted(unknown),
            "duplicate_ids": sorted(duplicates),
            "rejected_ids": sorted(rejected),
            "invalid_ticket_count": unticketed,
            "mixed_ticket_sources": mixed_sources,
        }
        motion = NO_VALUE
        if accepted:
            motion = {
                "schema": "hand_eye_motion_v1",
                "run_id": manifest["run_id"],
                "clock_domain": manifest["clock_domain"],
                "robot_track": manifest["robot_track"],
                "observations": [
                    {
                        "id": row["id"],
                        "role": row["role"],
                        "stamp_ns": row["stamp_ns"],
                        "run_id": manifest["run_id"],
                        "pose": poses[row["id"]],
                    }
                    for row in observations
                ],
            }
        return Result(
            {"motion": motion, "report": report},
            passed=accepted,
            fail_reasons=[] if accepted else ["hand_eye_observation_identity_mismatch"],
            message=f"{report['matched_count']}/{len(expected)} capture IDs matched",
        )
