"""Verify independent conveyor offset fit and holdout qualification."""

import json
from copy import deepcopy
from pathlib import Path
from shutil import copytree

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.assistant_cli import main
from opencv_dataflow.conveyor_witness_audit import audit_conveyor_witnesses
from opencv_dataflow.conveyor_witness_offset import qualify_conveyor_offset

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)


def test_relocated_audits_fit_and_qualify_a_frozen_offset(tmp_path, capsys):
    case = tmp_path / "case"
    copytree(CASE, case)
    audits = {}
    for kind in ("fit", "holdout"):
        saved = tmp_path / f"{kind}.json"
        with ProjectSession.open(case / f"conveyor_offset_{kind}_replay.json") as session:
            session.save(saved)
        with ProjectSession.open(saved) as session:
            run = session.run(all_images=True)
        witnesses = json.loads(
            (case / f"assets/offset_{kind}_witnesses.json").read_text(encoding="utf-8")
        )
        audit = audit_conveyor_witnesses(run, witnesses, "witness")
        assert audit["replay_complete"]
        assert not audit["issues"]
        assert audit["timing"]["measurement_count"] == 2
        # Both source audits can fail the original raw timing tolerance. They still
        # contain valid independent pairs for assessing the correction.
        assert audit["counts"] == {"rejected_prediction": 2}
        audits[kind] = audit

    fit, holdout = audits["fit"], audits["holdout"]
    fit_path, hold_path = tmp_path / "fit-audit.json", tmp_path / "holdout-audit.json"
    fit_path.write_text(json.dumps({"api_version": 1, "ok": False, "data": fit}), encoding="utf-8")
    hold_path.write_text(json.dumps(holdout), encoding="utf-8")

    capsys.readouterr()
    assert (
        main(
            [
                "qualify-conveyor-offset",
                str(fit_path),
                str(hold_path),
                "--maximum-residual-counts",
                "1",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)["data"]
    assert result["approved_offset_counts"] == 3
    assert result["fit"]["max_absolute_residual_counts"] == 0
    assert result["holdout"]["max_absolute_error_counts"] == 4
    assert result["holdout"]["max_absolute_residual_counts"] == 1
    assert [row["error_counts"] for row in result["holdout"]["pairs"]] == [4, 3]
    assert [row["residual_counts"] for row in result["holdout"]["pairs"]] == [1, 0]

    held = qualify_conveyor_offset(fit, holdout, maximum_residual_counts=0)
    assert held["candidate_offset_counts"] == 3
    assert held["approved_offset_counts"] is None
    assert held["reasons"] == ["holdout_residual_exceeds_limit"]

    altered_fit = deepcopy(fit)
    row = altered_fit["witnesses"][0]
    row["predictions"][0]["predicted_encoder_count"] -= 4
    row["predictions"][0]["error_counts"] += 4
    inconsistent = qualify_conveyor_offset(altered_fit, holdout, maximum_residual_counts=1)
    assert inconsistent["candidate_offset_counts"] == 5
    assert inconsistent["approved_offset_counts"] is None
    assert "fit_residual_exceeds_limit" in inconsistent["reasons"]

    overlapping = qualify_conveyor_offset(fit, fit, maximum_residual_counts=1)
    assert overlapping["candidate_offset_counts"] is None
    assert overlapping["reasons"] == ["recordings_overlap"]

    different = deepcopy(holdout)
    different["line"][0][0] += 1
    assert qualify_conveyor_offset(fit, different, maximum_residual_counts=1)["reasons"] == [
        "line_or_camera_frame_mismatch"
    ]

    partial = deepcopy(holdout)
    partial["replay_complete"] = False
    assert qualify_conveyor_offset(fit, partial, maximum_residual_counts=1)["reasons"] == [
        "holdout_incomplete_evidence"
    ]
