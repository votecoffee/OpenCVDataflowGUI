"""Check local depth evidence and replay the real floor witnesses after Save As."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.plane_witnesses import VerifyPlaneWitnesses
from opencv_dataflow.tickets import TicketClock


def test_each_witness_has_its_own_inclusive_limits_and_coverage():
    distances = np.array([[0.004, -0.004, 0.009, 0.009], [0.0, 0.0, np.nan, 0.009]], np.float32)
    labels = np.array([[1, 1, 2, 2], [0, 0, 2, 2]], np.uint16)
    validity = np.ones_like(labels, dtype=np.uint8)
    validity[1, 3] = 0
    block = VerifyPlaneWitnesses(parameters={"minimum_samples": 1, "minimum_coverage": 0.75})
    result = block.execute({"residual": distances, "witnesses": labels, "valid_mask": validity})
    assert result is not None, block.error
    reference, sparse = result.outputs["report"]["witnesses"]
    assert reference["passed"] and reference["p95_absolute_mm"] == pytest.approx(4.0)
    assert sparse["valid_pixels"] == 2 and sparse["coverage"] == 0.5
    assert sparse["reasons"] == ["plane_witness_insufficient_coverage"]
    assert sparse["median_mm"] is None and sparse["p95_absolute_mm"] is None
    assert result.outputs["unobserved_mask"].tolist() == [[0, 0, 0, 0], [0, 0, 255, 255]]
    assert result.outputs["outlier_mask"].tolist() == [[0, 0, 255, 255], [0, 0, 0, 0]]

    block.set_graphics_mode("off")
    block.parameters["minimum_coverage"] = 0.5
    result = block.execute({"residual": distances, "witnesses": labels, "valid_mask": validity})
    assert {r["code"] for r in result.fail_reasons} == {"plane_witness_bias", "plane_witness_p95"}
    assert result.outputs["report"]["witnesses"][1]["median_mm"] == pytest.approx(9.0)
    assert not result.drawings


def test_many_failing_witnesses_have_bounded_ticket_diagnostics():
    labels = np.arange(1, 33, dtype=np.uint16)[None, :]
    distances = np.full(labels.shape, -12, np.float32)
    block = VerifyPlaneWitnesses(parameters={"input_units": "mm", "minimum_samples": 1})
    result = block.execute({"residual": distances, "witnesses": labels})
    assert result is not None and not result.passed, block.error
    assert len(result.fail_reasons) == 2
    assert "32" in result.fail_reasons[0]["message"]
    assert {row["median_mm"] for row in result.outputs["report"]["witnesses"]} == {-12}


@pytest.mark.parametrize("conflict", ["frame", "ticket"])
def test_witness_frame_and_ticket_must_correspond(conflict):
    labels = np.ones((2, 2), np.uint8)
    distances = np.ones((2, 2), np.float32)
    clock = TicketClock()
    ticket = clock.issue("depth")
    witness_ticket = clock.issue("depth") if conflict == "ticket" else ticket
    root = "witness" if conflict == "frame" else "camera"
    block = VerifyPlaneWitnesses()
    result = block.execute({
        "residual": ValuePacket(distances, {"ticket": ticket, "spatial": frame([2, 2], "camera")}),
        "witnesses": ValuePacket(
            labels, {"ticket": witness_ticket, "spatial": frame([2, 2], root)},
        ),
    })
    assert result is None and block.error_kind == "invalid"
    assert ("share a grid" if conflict == "frame" else "refer to one ticket") in block.error


@pytest.mark.local_examples
def test_wisdom_floor_witnesses_expose_failures_that_pooling_passes(tmp_path):
    case = Path(__file__).resolve().parents[1] / "examples/applications/wisdom_support_plane"
    moved = tmp_path / "relocated"
    shutil.copytree(case, moved)
    provenance = json.loads((moved / "floor_witness_provenance.json").read_bytes())
    for name, digest in provenance["png_sha256"].items():
        data = (moved / "assets" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
    saved = tmp_path / "reopened.json"
    with ProjectSession.open(moved / "floor_witnesses.json") as session:
        session.save(saved)

    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        expected = [
            (480, -1.104, set()),
            (480, -13.222, {"plane_witness_bias", "plane_witness_p95"}),
            (0, None, {"plane_witness_insufficient_coverage"}),
        ]
        for usable, median, failures in expected:
            graph.run()
            assert graph.blocks["plane"].last_result.outputs["report"]["fit_inliers"] == 37899
            pooled = graph.blocks["pooled"].last_result
            assert pooled.passed
            independent = graph.blocks["independent"].last_result
            wide, small = independent.outputs["report"]["witnesses"]
            assert wide["passed"] and wide["valid_pixels"] == 15600
            assert small["valid_pixels"] == usable
            if median is None:
                assert small["median_mm"] is None
                assert np.count_nonzero(independent.outputs["unobserved_mask"]) == 480
            else:
                assert small["median_mm"] == pytest.approx(median, abs=0.01)
            result = graph.blocks["judge"].last_result
            assert result.final_judgment is (not failures)
            assert {reason["code"] for reason in result.fail_reasons} == failures
            assert graph.blocks["review"].last_result.message.startswith("Overlaid 1 layers")
        assert [row["state"] for row in graph.filmstrip.snapshot()] == ["pass", "fail", "fail"]
