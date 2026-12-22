"""Replay the portable station application on real photos and known changes."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.camera_health import load_reference
from opencv_dataflow.core import Graph

CASE = Path(__file__).resolve().parents[1] / "examples/applications/camera_health"


@pytest.mark.local_examples
def test_tote_station_health_replay_preserves_measurements_and_ticket_graphics(tmp_path):
    moved = tmp_path / "station"
    shutil.copytree(CASE, moved)
    provenance = json.loads((moved / "provenance.json").read_bytes())
    for filename, sha256 in provenance["asset_sha256"].items():
        assert hashlib.sha256((moved / "assets" / filename).read_bytes()).hexdigest() == sha256

    registry = builtin_registry()
    graph = Graph.load(moved / "project.json", registry)
    target = tmp_path / "reopened.json"
    try:
        graph.save(target)
    finally:
        graph.close()

    graph = Graph.load(target, registry)
    graph.filmstrip_enabled = True
    monitor = graph.blocks["monitor"]
    pinned = target.parent / monitor.parameters["reference_path"]
    reference = pinned.read_bytes()
    reports = {}
    try:
        assert validate_graph(graph)["valid"]
        for filename, state in provenance["cases"].items():
            graph.run()
            assert not monitor.error
            result = monitor.last_result
            assert result.outputs["state"] == state
            assert result.passed == (state != "alarm")
            expected_mask = graph.blocks["mover_area"].last_result.outputs["mask"]
            np.testing.assert_array_equal(result.outputs["foreground_mask"], expected_mask)
            report = result.outputs["report"]
            assert report["reference_is_frozen"] and report["capture_count"] == 1
            assert monitor.parameters["reference_sha256"] == report["reference_sha256"]
            reports[filename] = report

        assert reports["P2S0835EOA.jpg"]["position"]["displacement_px"] == pytest.approx(
            0.70, abs=0.10,
        )
        assert [(row["check"], row["name"]) for row in reports["OAR1KXNIME.jpg"]["checks"]
                if row["state"] == "warning"] == [("focus", "Upper rail")]
        assert {row["check"] for row in reports["dimmed.png"]["checks"]
                if row["state"] == "warning"} == {"lighting"}
        assert reports["shifted.png"]["position"]["displacement_px"] == pytest.approx(
            5, abs=0.30,
        )

        filmstrip = graph.filmstrip.snapshot()
        assert [(row["filename"], row["state"]) for row in filmstrip] == [
            (name, "fail" if state == "alarm" else "pass")
            for name, state in provenance["cases"].items()
        ]
        assert all(row["override"] and row["thumbnail"] != row["source_thumbnail"]
                   for row in filmstrip)
        tickets = graph.ticket_results.snapshot()["tickets"]
        assert [row["status"] for row in tickets] == ["final_pass"] * 4 + ["final_fail"] * 2
        assert pinned.read_bytes() == reference
    finally:
        graph.close()


@pytest.mark.local_examples
def test_tote_fiducials_distinguish_missing_evidence_from_measured_shift(tmp_path):
    moved = tmp_path / "station"
    shutil.copytree(CASE, moved)
    target = tmp_path / "reopened position comparison.json"
    registry = builtin_registry()
    graph = Graph.load(moved / "fiducial_placement.json", registry)
    try:
        graph.save(target)
    finally:
        graph.close()
    graph = Graph.load(target, registry)
    graph.filmstrip_enabled = True
    try:
        assert validate_graph(graph)["valid"]
        fixture, floor = (graph.blocks[name] for name in ("fixture", "floor"))
        models = [
            load_reference(target.parent / block.parameters["reference_path"],
                           block.parameters["reference_sha256"], include_history=True)
            for block in (fixture, floor)
        ]
        assert models[0].info["settings"] == models[1].info["settings"]
        assert models[0].info["training_image_sha256"] == models[1].info["training_image_sha256"]
        np.testing.assert_array_equal(models[0].history, models[1].history)
        for ticket, expected in [
            ("EZ5895NGB8.jpg", ("healthy", "healthy")),
            ("P2S0835EOA.jpg", ("healthy", "alarm")),
            ("OAR1KXNIME.jpg", ("healthy", "alarm")),
            ("shifted.png", ("alarm", "alarm")),
        ]:
            graph.run()
            for block, state in zip((fixture, floor), expected, strict=True):
                assert not block.error
                result = block.last_result
                assert result.outputs["state"] == state
                assert result.payloads["report"]["ticket"]["value"] == ticket
                report = result.outputs["report"]
                assert report["reference_is_frozen"] and report["capture_count"] == 1
                position = report["position"]
                assert len(position["fiducials"]) == 2
                if block is floor and ticket in ("P2S0835EOA.jpg", "OAR1KXNIME.jpg"):
                    assert position["state"] == "unavailable"
                    assert not any(row["found"] for row in position["fiducials"])
                    assert result.outputs["transform"] is None
                    assert result.fail_reasons[0]["code"] == (
                        "camera_position_fiducial_missing_or_ambiguous"
                    )
                else:
                    assert position["state"] == "measured"
                    assert all(row["found"] for row in position["fiducials"])
                    assert position["displacement_px"] == pytest.approx(
                        5 if ticket == "shifted.png" else 0, abs=0.75,
                    )
                if ticket == "shifted.png":
                    assert result.fail_reasons[0]["code"] == "camera_position_alarm"
            assert graph.blocks["judgment"].last_result.outputs["judgment"]["passed"] == (
                expected[0] != "alarm"
            )
        filmstrip = graph.filmstrip.snapshot()
        assert [row["state"] for row in filmstrip] == ["pass", "pass", "pass", "fail"]
        assert all(row["override"] for row in filmstrip)
    finally:
        graph.close()


@pytest.mark.local_examples
def test_tote_clipping_detects_dark_and_bright_saturation_after_save_as(tmp_path):
    moved = tmp_path / "station"
    shutil.copytree(CASE, moved)
    target = tmp_path / "reopened clipping.json"
    registry = builtin_registry()
    original = Graph.load(moved / "lighting_clipping.json", registry)
    try:
        original.save(target)
    finally:
        original.close()

    graph = Graph.load(target, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        cases = (
            ("EZ5895NGB8.jpg", "healthy", 0, 0),
            ("lighting_clip_warning.png", "warning", 3.678, 0),
            ("lighting_clip_high.png", "alarm", 6.954, 0),
            ("lighting_clip_low.png", "alarm", 0, 6.897),
        )
        for name, state, bright, dark in cases:
            graph.run()
            result = graph.blocks["monitor"].last_result
            report = result.outputs["report"]
            assert report["intensity_channels"] == ["B", "G", "R"]
            assert all(row["state"] == "healthy"
                       for row in report["checks"] if row["check"] == "lighting")
            clip, = [row for row in report["checks"]
                     if row["check"] == "lighting_clipping" and row["name"] == "Left fixture"]
            assert clip["state"] == state == report["state"]
            assert clip["bright_increase_points"] == pytest.approx([bright, 0, 0], abs=0.01)
            assert max(0, clip["dark_increase_points"][0]) == pytest.approx(dark, abs=0.01)
            polygons = result.drawings["camera health"].objects
            assert polygons[0].color == {
                "healthy": (80, 210, 80), "warning": (0, 190, 255), "alarm": (60, 60, 240),
            }[state]
            final = graph.blocks["judgment"].last_result
            assert final.payloads["judgment"]["ticket"]["value"] == name
            assert final.final_judgment is (state != "alarm")
            assert [r["code"] for r in final.fail_reasons] == (
                ["camera_lighting_clipping_alarm"] if state == "alarm" else []
            )
        assert [(row["filename"], row["state"]) for row in graph.filmstrip.snapshot()] == [
            (name, "fail" if state == "alarm" else "pass") for name, state, _, _ in cases
        ]
    finally:
        graph.close()
