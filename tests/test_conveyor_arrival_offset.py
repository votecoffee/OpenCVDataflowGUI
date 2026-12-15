"""Check approved offset application and recorded conveyor replay."""

import json
from copy import deepcopy
from pathlib import Path
from shutil import copytree

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.assistant_cli import main
from opencv_dataflow.conveyor_arrival_offset import ApplyConveyorOffset
from opencv_dataflow.conveyor_witness_audit import audit_conveyor_witnesses
from opencv_dataflow.conveyor_witness_offset import qualify_conveyor_offset
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)


def inputs(count=2**60 + 1):
    qualification = json.loads(
        (CASE / "assets/conveyor_arrival_qualification.json").read_text(encoding="utf-8")
    )
    clock = TicketClock()
    spatial = deepcopy(qualification["spatial"])
    crossing = {
        "model": "conveyor_crossings_v1",
        "line": deepcopy(qualification["line"]),
        "image_size": spatial["image_size"],
        "count": 1,
        "items": [
            {
                "track_id": "part",
                "crossing_encoder_count": count,
                "direction": qualification["direction"],
                "point_pixels": [105, 62.5],
                "source_capture_after": clock.issue("frames"),
            }
        ],
    }
    return {
        "crossings": ValuePacket(crossing, {"spatial": spatial, "ticket": clock.issue("encoder")}),
        "qualification": {"api_version": 1, "ok": True, "data": qualification},
    }


def test_arrival_retains_original_count_and_query_ticket():
    data = inputs()
    crossing = data["crossings"]
    result = ApplyConveyorOffset().execute(data)
    assert result.passed
    [item] = result.outputs["arrivals"]["items"]
    assert item == {**crossing.value["items"][0], "arrival_encoder_count": 2**60 + 4}
    assert result.outputs["arrivals"]["model"] == "conveyor_arrivals_v1"
    assert result.payloads["arrivals"]["ticket"] == crossing.payload["ticket"]
    assert "arrival_encoder_count" not in crossing.value["items"][0]
    assert result.outputs["report"]["qualification"]["offset_counts"] == 3


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("failed_approval", "conveyor_offset_qualification_unavailable"),
        ("tampered_residual", "conveyor_offset_qualification_unavailable"),
        ("different_line", "conveyor_offset_context_mismatch"),
        ("different_grid", "conveyor_offset_context_mismatch"),
        ("different_direction", "conveyor_offset_context_mismatch"),
        ("different_source", "conveyor_offset_context_mismatch"),
        ("overflow", "conveyor_offset_count_invalid"),
    ],
)
def test_offset_withholds_an_inapplicable_batch(change, reason):
    data = inputs(2**63 - 2 if change == "overflow" else 300)
    crossing = data["crossings"]
    qualification = data["qualification"]["data"]
    if change == "failed_approval":
        qualification.update(passed=False, approved_offset_counts=None)
    elif change == "tampered_residual":
        qualification["holdout"]["pairs"][0]["residual_counts"] += 1
    elif change == "different_line":
        crossing.value["line"][0][0] += 1
    elif change == "different_grid":
        crossing.payload["spatial"]["root_id"] = "other_camera:image"
    elif change == "different_direction":
        crossing.value["items"][0]["direction"] = "negative_to_positive"
    elif change == "different_source":
        crossing.value["items"][0]["source_capture_after"]["source"] = "other_camera"
    result = ApplyConveyorOffset().execute(data)
    assert not result.passed
    assert result.outputs["arrivals"] is NO_VALUE
    assert result.outputs["report"]["reason"] == reason


def test_saved_project_applies_the_qualification_after_relocation_and_save_as(tmp_path):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "reopened.json"
    with ProjectSession.open(case / "conveyor_offset_application_replay.json") as session:
        session.save(saved)
    crossings, arrivals = [], []
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        block = graph.blocks["arrival_offset"]
        for _ in range(15):
            graph.run()
            crossing = graph.blocks["crossing"]
            crossings.extend(crossing.current_emissions.get("crossings", ()))
            arrivals.extend(block.current_emissions.get("arrivals", ()))
        assert graph.sources_exhausted()

    assert len(crossings) == len(arrivals) == 2
    for raw, corrected, expected in zip(crossings, arrivals, [(288, 291), (326, 329)], strict=True):
        [original] = raw.value["items"]
        [arrival] = corrected.value["items"]
        assert corrected.payload["ticket"] == raw.payload["ticket"]
        assert (original["crossing_encoder_count"], arrival["arrival_encoder_count"]) == expected
        assert arrival == {**original, "arrival_encoder_count": expected[1]}


def test_corrected_replay_audits_both_estimates_and_checks_provenance(tmp_path, capsys):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "corrected.json"
    with ProjectSession.open(case / "conveyor_offset_application_replay.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        receipt = session.run(all_images=True)
    witness_path = case / "assets/offset_holdout_witnesses.json"
    witness = json.loads(witness_path.read_text(encoding="utf-8"))
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    capsys.readouterr()
    assert (
        main(
            [
                "audit-conveyor-witnesses",
                str(receipt_path),
                "--witnesses",
                str(witness_path),
                "--block",
                "arrival_witness",
                "--offset",
                "arrival_offset",
            ]
        )
        == 0
    )
    corrected = json.loads(capsys.readouterr().out)["data"]
    raw = audit_conveyor_witnesses(receipt, witness, "witness")
    assert corrected["estimate_basis"] == "corrected_arrival"
    assert corrected["counts"] == {"verified": 2}
    assert raw["estimate_basis"] == "crossing"
    assert raw["counts"] == {"rejected_prediction": 2}
    assert corrected["uncorrected_timing"] == raw["timing"]
    assert corrected["uncorrected_timing"]["max_absolute_error_counts"] == 4
    assert corrected["timing"]["max_absolute_error_counts"] == 1
    first, second = [row["predictions"][0] for row in corrected["witnesses"]]
    assert (first["crossing_encoder_count"], first["predicted_encoder_count"]) == (288, 291)
    assert (first["uncorrected_error_counts"], first["error_counts"]) == (4, 1)
    assert (second["uncorrected_error_counts"], second["error_counts"]) == (3, 0)
    qualification = json.loads(
        (case / "assets/conveyor_arrival_qualification.json").read_text(encoding="utf-8")
    )
    reused = audit_conveyor_witnesses(
        receipt,
        witness,
        "arrival_witness",
        offset_id="arrival_offset",
        qualification=qualification,
    )
    assert not reused["passed"]
    assert not reused["independence"]["independent_recording"]
    assert reused["independence"]["overlapping_witness_ids"] == ["lower_latch", "upper_latch"]
    assert reused["issues"] == [{"code": "qualification_witness_reuse"}]

    with pytest.raises(ValueError, match="original crossing counts"):
        qualify_conveyor_offset(corrected, raw, maximum_residual_counts=1)

    offset = next(
        record
        for run in receipt["runs"]
        for record in run["blocks"]
        if record["id"] == "arrival_offset" and record["emitted"].get("arrivals")
    )
    offset["emitted"].pop("arrivals")
    incomplete = audit_conveyor_witnesses(
        receipt, witness, "arrival_witness", offset_id="arrival_offset"
    )
    assert not incomplete["passed"]
    assert {issue["code"] for issue in incomplete["issues"]} == {
        "arrival_crossing_mismatch",
        "crossing_report_mismatch",
    }


def test_independent_replay_binds_the_frozen_qualification(tmp_path, capsys):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "independent.json"
    with ProjectSession.open(case / "conveyor_offset_independent_replay.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        receipt = session.run(all_images=True)
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    witness_path = case / "assets/offset_independent_witnesses.json"
    qualification_path = case / "assets/conveyor_arrival_qualification.json"
    capsys.readouterr()
    assert (
        main(
            [
                "audit-conveyor-witnesses",
                str(receipt_path),
                "--witnesses",
                str(witness_path),
                "--block",
                "arrival_witness",
                "--offset",
                "arrival_offset",
                "--qualification",
                str(qualification_path),
            ]
        )
        == 0
    )
    audit = json.loads(capsys.readouterr().out)["data"]
    assert audit["independence"]["independent_recording"]
    assert audit["independence"]["overlapping_witness_ids"] == []
    assert audit["counts"] == {"verified": 2}
    assert audit["uncorrected_timing"]["max_absolute_error_counts"] == 4
    assert audit["timing"]["max_absolute_error_counts"] == 1
    assert [row["predictions"][0]["error_counts"] for row in audit["witnesses"]] == [-1, 1]

    witness = json.loads(witness_path.read_text(encoding="utf-8"))
    different = json.loads(qualification_path.read_text(encoding="utf-8"))
    different["maximum_residual_counts"] = 2
    rejected = audit_conveyor_witnesses(
        receipt, witness, "arrival_witness", offset_id="arrival_offset", qualification=different
    )
    assert not rejected["passed"]
    assert {issue["code"] for issue in rejected["issues"]} == {"applied_qualification_mismatch"}
