"""Replay the portable station application on real photos and known changes."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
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
