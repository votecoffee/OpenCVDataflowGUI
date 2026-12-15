import json
from copy import deepcopy
from pathlib import Path
from shutil import copytree

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.geometry3d_common import pose_matrix, pose_record
from opencv_dataflow.hand_eye_observations import AssembleHandEyeMotion
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.payloads import NO_VALUE, FlowGroup, ValuePacket
from opencv_dataflow.tickets import TicketClock

EPOCH = 1_760_000_000_000_000_017
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/applications/charuco_timing"


def observations():
    clock = TicketClock()
    images, packets = [], []
    for i in range(5):
        capture_id = f"capture_{i}.png"
        images.append(
            dict(id=capture_id, stamp_ns=EPOCH + 23 * i, role="held_out" if i == 2 else "train")
        )
        pose = pose_record(pose_matrix(np.eye(3), [i, 0, 1]), "target", "camera", "m")
        packets.append(ValuePacket(pose, {"ticket": clock.issue("file", "external", capture_id)}))
    manifest = dict(
        schema="hand_eye_motion_manifest_v1",
        run_id="reference",
        clock_domain="acquisition",
        robot_track=[
            dict(
                run_id="reference",
                stamp_ns=EPOCH + 60 * i,
                pose=pose_record(pose_matrix(np.eye(3), [0, i, 0]), "tool", "base", "m"),
            )
            for i in range(3)
        ],
        observations=images,
    )
    return manifest, packets


def assemble(manifest, packets):
    group = FlowGroup(tuple(packets), ("file",) * len(packets))
    return AssembleHandEyeMotion().process({"poses": group, "manifest": manifest})


def test_binds_shuffled_pose_tickets_to_manifest_stamps_and_roles():
    manifest, packets = observations()
    original = deepcopy(manifest)
    result = assemble(manifest, packets[::-1])
    assert result.passed
    motion = result.outputs["motion"]
    assert motion["schema"] == "hand_eye_motion_v1"
    assert motion["robot_track"] == manifest["robot_track"]
    assert motion["observations"] == [
        dict(row, pose=packet.value, run_id="reference")
        for row, packet in zip(manifest["observations"], packets, strict=True)
    ]
    assert manifest == original


@pytest.mark.parametrize(
    ("change", "diagnostic", "expected"),
    [
        ("missing", "missing_ids", ["capture_4.png"]),
        ("repeat", "duplicate_ids", ["capture_0.png"]),
        ("unknown", "unknown_ids", ["different.png"]),
        ("unticketed", "invalid_ticket_count", 1),
        ("rejected", "rejected_ids", ["capture_4.png"]),
        ("other_source", "mixed_ticket_sources", True),
    ],
)
def test_withholds_motion_on_capture_mismatch(change, diagnostic, expected):
    manifest, packets = observations()
    if change == "missing":
        packets.pop()
    elif change == "repeat":
        packets.append(packets[0])
    elif change == "unknown":
        packets[-1].payload["ticket"]["value"] = "different.png"
    elif change == "unticketed":
        packets[-1].payload.clear()
    elif change == "rejected":
        packets[-1].payload["outcome"] = {
            "model": "tool_outcome_v1",
            "passed": True,
            "chain_passed": False,
            "source": {"id": "pose"},
        }
    else:
        packets[-1].payload["ticket"]["source"] = "other_file"
    result = assemble(manifest, packets)
    assert not result.passed
    assert result.outputs["motion"] is NO_VALUE
    assert result.outputs["report"][diagnostic] == expected


@pytest.mark.parametrize("stamp", [EPOCH, float(EPOCH + 23)])
def test_requires_strictly_increasing_integer_stamps(stamp):
    manifest, packets = observations()
    manifest["observations"][1]["stamp_ns"] = stamp
    with pytest.raises(ValidationError, match="nanosecond|increase strictly"):
        assemble(manifest, packets)


def test_saved_image_replay_measures_the_offset_and_withholds_for_a_missed_board(tmp_path):
    case = tmp_path / "relocated"
    copytree(EXAMPLE, case)
    manifest = json.loads((case / "assets/motion_manifest.json").read_text(encoding="utf-8"))
    rows = manifest["observations"]
    saved = tmp_path / "saved" / "replay.json"
    saved.parent.mkdir()
    with ProjectSession.open(case / "charuco_timing.json") as session:
        session.save(saved)

    with ProjectSession.open(saved) as session:
        assert validate_graph(session.graph)["valid"]
        blocks = session.graph.blocks
        fits = 0
        for row in rows:
            session.graph.run()
            assert blocks["board"].last_result.outputs["corner_count"] >= 16
            assert blocks["pose"].last_result.outputs["rms"] <= 0.5
            assert (
                blocks["pose"].current_emissions["pose"][0].payload["ticket"]["value"] == row["id"]
            )
            fits += bool(blocks["fit"].current_emissions.get("correction"))
        assert session.graph.sources_exhausted()
        assert fits == 1
        result = blocks["fit"].last_result
        assert result.outputs["offset_ms"] == pytest.approx(35, abs=0.6)
        report = result.outputs["report"]
        assert report["status"] == "accepted"
        assert report["held_out_views_used_in_fit"] == 0
        for role, split in (("train", "fit"), ("held_out", "heldout")):
            stamps = [
                (sample["id"], sample["image_stamp_ns"]) for sample in report[split]["samples"]
            ]
            assert stamps == [(row["id"], row["stamp_ns"]) for row in rows if row["role"] == role]
        assert report["heldout"]["translation_rms_mm"] < 2
        assert report["heldout"]["rotation_rms_degrees"] < 0.4

    image_path = case / "assets" / rows[0]["id"]
    ok, blank = cv2.imencode(".png", np.full((600, 800), 237, np.uint8))
    assert ok
    image_path.write_bytes(blank.tobytes())
    with ProjectSession.open(saved) as session:
        blocks = session.graph.blocks
        session.graph.run()
        assert blocks["board"].state == "fail"
        assert not blocks["pose"].current_emissions.get("pose")
        for _ in rows[1:]:
            session.graph.run()
        assert session.graph.sources_exhausted()
        assert not blocks["batch"].current_emissions.get("group")
        assert blocks["batch"].last_result.outputs["queued"] == len(rows) - 1
        assert blocks["fit"].last_result is None
