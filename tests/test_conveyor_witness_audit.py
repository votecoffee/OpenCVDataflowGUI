"""Account for predictions and independently labeled witness arrivals."""

import json
from copy import deepcopy
from pathlib import Path
from shutil import copytree

import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.assistant_cli import main
from opencv_dataflow.conveyor_witness import witness_digest
from opencv_dataflow.conveyor_witness_audit import audit_conveyor_witnesses
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)


def read_witness(name="unpredicted"):
    return json.loads((CASE / f"assets/downstream_witness_{name}.json").read_text(encoding="utf-8"))


def example_receipt(witness):
    clock = TicketClock()
    camera = [
        clock.issue("frames", "external", row["capture"]["value"]) for row in witness["witnesses"]
    ]
    verified = witness["witnesses"][0]
    report = {
        "witness_sha256": witness_digest(witness),
        "crossing_count": 1,
        "rows": [
            {
                "witness_id": verified["id"],
                "witness_encoder_count": verified["encoder_count"],
                "capture": camera[0],
                "reason": None,
                "error_counts": 0,
                "track_id": "part_001",
                "predicted_encoder_count": verified["encoder_count"],
            }
        ],
    }
    return {
        "complete": True,
        "stop_reason": "sources_exhausted",
        "runs": [
            {
                "blocks": [
                    {
                        "id": "frames",
                        "state": "pass",
                        "emitted": {"image": 1, "ticket": 1},
                        "payloads": {"image": {"ticket": ticket}, "ticket": {"ticket": ticket}},
                    },
                    {
                        "id": "line",
                        "type": "sequence.conveyor_line_crossings",
                        "state": "pass",
                        "emitted": {"crossings": 1} if cycle == 0 else {},
                        "outputs": {
                            "crossings": {
                                "items": [
                                    {
                                        "track_id": "part_001",
                                        "source_capture_after": ticket,
                                        "crossing_encoder_count": verified["encoder_count"],
                                    },
                                ]
                            }
                        },
                    },
                    {
                        "id": "witness",
                        "type": "inspection.verify_conveyor_crossings",
                        "state": "pass",
                        "emitted": {"report": 1} if cycle == 0 else {},
                        "outputs": {"report": report},
                    },
                ]
            }
            for cycle, ticket in enumerate(camera)
        ],
    }


def test_audit_uses_fresh_outputs_and_distinguishes_missing_camera_from_miss():
    witness = read_witness()
    receipt = example_receipt(witness)
    audit = audit_conveyor_witnesses(receipt, witness, "witness")
    assert not audit["passed"]
    assert audit["counts"] == {"missed_prediction": 1, "verified": 1}
    assert audit["witnesses"][0]["capture_cycles"] == 1
    assert audit["witnesses"][1]["predictions"] == []
    assert audit["timing"]["measurement_count"] == 1
    assert audit["timing"]["unmeasured_witness_count"] == 1
    assert audit["timing"]["repeatability_stdev_counts"] is None

    receipt["runs"].pop()
    audit = audit_conveyor_witnesses(receipt, witness, "witness")
    assert audit["counts"] == {"capture_not_replayed": 1, "verified": 1}

    receipt.update(complete=False, stop_reason="max_runs")
    audit = audit_conveyor_witnesses(receipt, witness, "witness")
    assert not audit["replay_complete"]
    assert audit["counts"] == {"unresolved": 1, "verified": 1}


def test_audit_refuses_revised_witness_and_reports_duplicate_and_unpaired_outputs():
    witness = read_witness()
    receipt = example_receipt(witness)
    tampered = deepcopy(witness)
    tampered["witnesses"][1]["encoder_count"] += 1
    with pytest.raises(ValueError, match="does not match"):
        audit_conveyor_witnesses(receipt, tampered, "witness")

    verifier = receipt["runs"][1]["blocks"][2]
    verifier["emitted"] = {"report": 1}
    verifier["outputs"] = deepcopy(verifier["outputs"])
    report = verifier["outputs"]["report"]
    extra = deepcopy(report["rows"][0])
    extra["capture"]["value"] = "some_other_capture.png"
    report["crossing_count"] = 2
    report["rows"].append(extra)
    line = receipt["runs"][1]["blocks"][1]
    line["emitted"] = {"crossings": 1}
    line["outputs"]["crossings"]["items"] = [
        {
            "track_id": row["track_id"],
            "source_capture_after": row["capture"],
            "crossing_encoder_count": row["predicted_encoder_count"],
        }
        for row in report["rows"]
    ]
    audit = audit_conveyor_witnesses(receipt, witness, "witness")
    assert audit["counts"] == {"ambiguous_prediction": 1, "missed_prediction": 1}
    assert audit["timing"]["measurement_count"] == 0
    assert audit["timing"]["mean_signed_error_counts"] is None
    assert audit["unpaired_predictions"] == [{"cycle": 2, **extra}]
    assert not audit["passed"]


def test_audit_checks_signed_error_with_exact_counts_and_excludes_wrong_direction():
    witness = read_witness("nominal")
    measured = 2**60 + 3
    witness["witnesses"][0]["encoder_count"] = measured
    receipt = example_receipt(witness)
    line, verifier = receipt["runs"][0]["blocks"][1:]
    line["outputs"]["crossings"]["items"][0]["crossing_encoder_count"] = measured - 1
    prediction = verifier["outputs"]["report"]["rows"][0]
    prediction["predicted_encoder_count"] = measured - 1
    prediction["error_counts"] = 0
    with pytest.raises(ValueError, match="Inconsistent encoder evidence"):
        audit_conveyor_witnesses(receipt, witness, "witness")
    prediction["error_counts"] = 1
    timing = audit_conveyor_witnesses(receipt, witness, "witness")["timing"]
    assert timing["mean_signed_error_counts"] == 1

    prediction["reason"] = "conveyor_witness_direction_mismatch"
    audit = audit_conveyor_witnesses(receipt, witness, "witness")
    assert audit["counts"] == {"rejected_prediction": 1}
    assert audit["timing"]["measurement_count"] == 0
    assert audit["timing"]["unmeasured_witness_count"] == 1


def test_no_predictions_in_an_exhausted_replay_still_fails_the_witness():
    witness = read_witness("nominal")
    receipt = example_receipt(witness)
    receipt["runs"][0]["blocks"][2]["emitted"] = {}
    audit = audit_conveyor_witnesses(receipt, witness, "witness")
    assert audit["counts"] == {"unresolved": 1}
    assert audit["issues"][0]["code"] == "crossing_report_mismatch"

    receipt["runs"][0]["blocks"][1]["emitted"] = {}
    audit = audit_conveyor_witnesses(receipt, witness, "witness")
    assert audit["counts"] == {"missed_prediction": 1}
    assert audit["replay_complete"] and not audit["passed"]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("nominal", {"verified": 1}),
        ("unpredicted", {"missed_prediction": 1, "verified": 1}),
        ("wide_bracket", {"missed_prediction": 1}),
        ("repeatability", {"rejected_prediction": 1, "verified": 1}),
    ],
)
def test_replay_receipt_audits_all_witnesses_after_relocation(tmp_path, capsys, name, expected):
    case = tmp_path / "relocated"
    copytree(CASE, case)
    recording = "nominal" if name == "wide_bracket" else name
    witness_path = case / f"assets/downstream_witness_{recording}.json"
    project = (
        "conveyor_witness_repeatability_replay.json"
        if name == "repeatability"
        else "conveyor_verified_crossing_replay.json"
    )
    with ProjectSession.open(case / project) as session:
        session.graph.blocks["witness"].parameters["path"] = f"assets/{witness_path.name}"
        if name == "wide_bracket":
            session.graph.blocks["crossing"].parameters["maximum_bracket_counts"] = 4
        save = tmp_path / "saved.json"
        session.save(save)
    with ProjectSession.open(save) as session:
        receipt = session.run(all_images=True)
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    capsys.readouterr()
    assert main(
        [
            "audit-conveyor-witnesses",
            str(receipt_path),
            "--witnesses",
            str(witness_path),
            "--block",
            "witness",
        ]
    ) == (0 if name == "nominal" else 1)
    response = json.loads(capsys.readouterr().out)
    audit = response["data"]
    assert audit["replay_complete"]
    assert not audit["issues"]
    assert audit["counts"] == expected
    if name == "repeatability":
        timing = audit["timing"]
        assert timing["measurement_count"] == 2
        assert timing["within_tolerance_count"] == timing["outside_tolerance_count"] == 1
        assert timing["unmeasured_witness_count"] == 0
        assert timing["mean_signed_error_counts"] == timing["median_signed_error_counts"] == 3
        assert timing["mean_absolute_error_counts"] == 3
        assert timing["rms_error_counts"] == pytest.approx(13**0.5)
        assert timing["repeatability_stdev_counts"] == pytest.approx(8**0.5)
        assert timing["worst_witness_ids"] == ["upper_lane_latch"]
        assert [row["predictions"][0]["error_counts"] for row in audit["witnesses"]] == [1, 5]
    elif name == "wide_bracket":
        assert audit["line_diagnostic_counts"]["bracket_too_wide"] == 1
        witness = audit["witnesses"][0]
        assert witness["predictions"] == []
        [diagnostic] = [
            row for row in witness["line_diagnostics"] if row["reason"] == "bracket_too_wide"
        ]
        assert diagnostic["encoder_before"] == 321
        assert diagnostic["encoder_after"] == 327
        assert diagnostic["bracket_counts"] == 6
        assert diagnostic["maximum_bracket_counts"] == 4
        assert diagnostic["source_capture_after"]["value"] == "frame_12.png"
    else:
        assert audit["witnesses"][0]["predictions"][0]["witness_encoder_count"] == 326
    if name == "unpredicted":
        assert audit["witnesses"][1]["capture"]["value"] == "frame_14.png"
        assert audit["witnesses"][1]["capture_cycles"] == 1
