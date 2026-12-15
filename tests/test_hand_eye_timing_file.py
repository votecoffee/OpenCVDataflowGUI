"""Test explicit, repeatable transfers from calibration to inspection."""

import hashlib
import json
from pathlib import Path
from shutil import copytree

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.hand_eye_timing_file import (
    TIMING_CONVENTION,
    LoadTimingCorrection,
    SaveTimingCorrection,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/applications/charuco_timing"


def approved():
    return {
        "correction": {
            "model": "pose_time_correction_v1",
            "clock": "real_capture_clock",
            "run_id": "calibration_031",
            "offset_ms": -17.4,
        },
        "report": {
            "model": "hand_eye_time_offset_report_v1",
            "status": "accepted",
            "convention": TIMING_CONVENTION,
            "run_id": "calibration_031",
            "clock_domain": "real_capture_clock",
            "offset_ms": -17.4,
            "failed_gates": [],
            "held_out_views_used_in_fit": 0,
            "heldout": {
                "sample_count": 6,
                "translation_rms_mm": 0.35,
                "rotation_rms_degrees": 0.04,
                "samples": [{"unused_detail": True}],
            },
        },
    }


def test_publish_round_trip_and_preserve_an_existing_correction(tmp_path):
    target = tmp_path / "delivered.json"
    save = SaveTimingCorrection(parameters={"path": str(target)})
    output = save.execute(approved())
    assert output is not None and output.passed, save.error
    raw = target.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert output.outputs["info"]["sha256"] == digest
    assert "samples" not in output.outputs["info"]["heldout"]

    load = LoadTimingCorrection(parameters={"path": str(target), "expected_sha256": digest})
    loaded = load.execute({})
    assert loaded is not None and loaded.passed, load.error
    assert loaded.outputs["correction"] == approved()["correction"]
    assert loaded.outputs["info"] == output.outputs["info"]
    assert save.execute(approved()) is None
    assert target.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "search_rejected"),
        ("run_id", "different_calibration"),
        ("offset_ms", -18),
        ("failed_gates", ["hand_eye_timing_heldout_rotation_rms_degrees"]),
        ("held_out_views_used_in_fit", 1),
        ("heldout", {"sample_count": 0}),
    ],
)
def test_save_requires_matching_approved_fit(tmp_path, field, value):
    target = tmp_path / "refused.json"
    save = SaveTimingCorrection(parameters={"path": str(target)})
    inputs = approved()
    inputs["report"][field] = value
    assert save.execute(inputs) is None
    assert not target.exists()


def test_load_refuses_corrupt_or_oversize_json(tmp_path):
    target = tmp_path / "corrupt.json"
    load = LoadTimingCorrection(parameters={"path": str(target)})
    duplicate = '{"model":"saved_hand_eye_timing_v1","model":"other"}'
    for raw, message in [
        (duplicate.encode(), "Duplicate"),
        (b"x" * 16385, "16 KiB"),
        (b'{"model":"pose_time_correction_v1"}', "saved hand"),
    ]:
        target.write_bytes(raw)
        assert load.execute({}) is None
        assert message in load.error
        assert not load.current_emissions


def test_saved_export_to_independent_measurement_and_hold_on_modified_file(tmp_path):
    case = tmp_path / "relocated"
    copytree(EXAMPLE, case)
    published = case / "exported_timing.json"
    with ProjectSession.open(case / "export_timing.json") as session:
        records = session.run(all_images=True)
        assert records["passed"]
        emissions = [
            block["emitted"].get("info", 0)
            for run in records["runs"]
            for block in run["blocks"]
            if block["id"] == "publish"
        ]
        assert len(emissions) == 24 and sum(emissions) == 1 and emissions[-1] == 1
        summary = session.graph.blocks["publish"].last_result.outputs["info"]
    assert summary["offset_ms"] == pytest.approx(35, abs=0.6)
    assert summary["heldout"]["sample_count"] == 6
    raw = published.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == summary["sha256"]
    assert json.loads(raw)["correction"]["run_id"] == "charuco_wrist_timing"

    adopted = tmp_path / "inspection" / "measurement.json"
    adopted.parent.mkdir()
    with ProjectSession.open(case / "apply_approved_timing.json") as session:
        parameters = session.graph.blocks["timing_file"].parameters
        parameters.update(path=published.name, expected_sha256=summary["sha256"])
        session.save(adopted)

    with ProjectSession.open(adopted) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        blocks = graph.blocks
        for _ in range(2):
            graph.run()
            assert blocks["verdict"].state == "pass"
            loaded = blocks["timing_file"].current_emissions["correction"][0]
            assert "ticket" not in loaded.payload
            pose = blocks["sync"].last_result.outputs["report"]
            assert pose["correction_run_id"] == "charuco_wrist_timing"
            assert pose["query_timestamp_ns"] - pose["capture_timestamp_ns"] == round(
                summary["offset_ms"] * 1e6
            )
            assert (
                blocks["replay"].current_emissions["depth"][0].payload["ticket"]
                == (blocks["sync"].current_emissions["accepted_capture"][0].payload["ticket"])
            )
        graph.run()
        assert blocks["sync"].last_result.outputs["report"]["status"] == "pose_bracket_too_wide"
        assert not blocks["measurement"].current_emissions
        assert not blocks["verdict"].current_emissions

    published.write_bytes(raw + b"\n")
    with ProjectSession.open(adopted) as session:
        session.graph.run()
        blocks = session.graph.blocks
        assert "pinned bytes" in blocks["timing_file"].error
        assert not blocks["sync"].current_emissions
        assert not blocks["measurement"].current_emissions
        assert not blocks["verdict"].current_emissions
