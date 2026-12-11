"""Check exported medical ToolBlock and batch results across a save/reopen."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.toolblocks import ToolBlock

pytest.importorskip("SimpleITK")

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/registration_toolblock"


def test_registration_definition_imports_as_independent_typed_instances():
    registry = builtin_registry()
    definition = _EXAMPLE / "register_and_score.toolblock.json"
    first, second = (ToolBlock.read(definition, registry) for _ in range(2))
    try:
        assert tuple(port.name for port in first.inputs if port.required) == (
            "fixed",
            "moving",
            "moving_labels",
            "reference_labels",
        )
        assert all(port.kind == "sitk" for port in first.inputs)
        assert {port.name: port.kind for port in first.outputs} == {
            "aligned_image": "sitk",
            "aligned_labels": "sitk",
            "transform_record": "data",
            "offset_xyz": "data",
            "metrics": "data",
        }
        first.parameters["minimum_dice"] = 0.85
        first.validate_parameters()
        assert second.parameters["minimum_dice"] == 0.65
        assert first.graph is not second.graph
    finally:
        first.close()
        second.close()


def test_medical_batch_records_failure_missing_image_and_later_pass(tmp_path):
    project = tmp_path / "reopened.json"
    with ProjectSession.open(_EXAMPLE / "registration_batch.json") as session:
        session.save(project)
    original = project.read_bytes()
    first, last = json.loads((_EXAMPLE / "cases.json").read_text(encoding="utf-8"))
    for case in (first, last):
        case["files"] = {
            role: str((_EXAMPLE / value).resolve()) for role, value in case["files"].items()
        }
    first["settings"]["minimum_dice"] = 0.9
    missing = {
        **last,
        "id": "missing-volume",
        "files": {**last["files"], "moving": "missing.nii.gz"},
    }
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps([first, missing, last]), encoding="utf-8")
    report = tmp_path / "batch-report.json"
    command = [
        sys.executable,
        str(_EXAMPLE / "run_cases.py"),
        str(manifest),
        "--project",
        str(project),
        "--report",
        str(report),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 1, result.stderr
    summary = json.loads(result.stdout)
    report_bytes = report.read_bytes()
    assert json.loads(report_bytes) == summary
    assert not summary["passed"]
    assert summary["counts"] == {"pass": 1, "fail": 1, "error": 1}
    rejected, error, accepted = summary["cases"]
    assert rejected["ticket"]["value"] == first["id"]
    assert rejected["metrics"]["dice"] == pytest.approx(0.704, abs=0.005)
    assert "label_dice" in {reason["code"] for reason in rejected["fail_reasons"]}
    assert error["case"] == "missing-volume" and "metrics" not in error
    assert "missing.nii.gz" in error["message"]
    assert accepted["ticket"]["value"] == last["id"]
    assert accepted["metrics"]["dice"] == pytest.approx(0.916, abs=0.005)
    assert accepted["transform_revision"] != rejected["transform_revision"]
    assert project.read_bytes() == original

    collision = subprocess.run(command, capture_output=True, text=True, check=False, timeout=90)
    assert collision.returncode == 2 and "Report already exists" in collision.stderr
    assert report.read_bytes() == report_bytes
