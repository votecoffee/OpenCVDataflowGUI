"""Check the recorded encoder source and an interleaved camera/encoder replay."""

import json
from pathlib import Path

import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.conveyor_query_audit import _missing_ranges
from opencv_dataflow.conveyor_witness_audit import audit_conveyor_witnesses

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)


@pytest.mark.parametrize("repeat", ["stop", "loop"])
def test_readings_preserve_exact_counts_and_a_trailing_gap(tmp_path, repeat):
    count = 2**60 + 1
    path = tmp_path / "counts.json"
    path.write_text(
        json.dumps({"schema": "encoder_query_replay_v1", "samples": [count, count, None]})
    )
    with ProjectSession(directory=tmp_path) as session:
        graph = session.graph
        source = graph.add(
            session.registry.create(
                "input.encoder_query_replay", parameters={"path": path.name, "repeat": repeat}
            )
        )
        tickets = []
        for _ in range(2):
            graph.run()
            [packet] = source.current_emissions["value"]
            assert packet.value == count and type(packet.value) is int
            tickets.append(packet.payload["ticket"])
            assert not graph.sources_exhausted()
        assert tickets[0]["sequence"] != tickets[1]["sequence"]
        graph.run()
        assert graph.sources_exhausted() is (repeat == "stop")
        assert source.state == "waiting"
        assert not source.current_emissions["value"] and not source.current_emissions["ticket"]
        [report] = source.current_emissions["report"]
        assert report.value["status"] == "missing_reading"
        assert "ticket" not in report.payload
        if repeat == "loop":
            graph.run()
            [looped] = source.current_emissions["value"]
            assert looped.value == count
            assert source.last_result.outputs["report"]["cycle"] == 1
        graph.invalidate()
        graph.run()
        [again] = source.current_emissions["value"]
        assert again.value == count


@pytest.mark.parametrize("invalid", [True, 5.0, 2**63])
def test_invalid_scalar_fails_before_any_recorded_reading(tmp_path, invalid):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"schema": "encoder_query_replay_v1", "samples": [1, invalid]}))
    with ProjectSession(directory=tmp_path) as session:
        source = session.graph.add(
            session.registry.create("input.encoder_query_replay", parameters={"path": path.name})
        )
        session.graph.run()
        assert source.state == "error" and "Cycle 2" in source.error
        assert not any(source.current_emissions.values())
        assert session.graph.sources_exhausted()


@pytest.mark.parametrize("case", ["irregular", "missing_sample"])
def test_recorded_gap_changes_the_arrival_outcome(case):
    with ProjectSession.open(CASE / f"conveyor_encoder_queries_{case}.json") as session:
        receipt = session.run(all_images=True)
    assert len(receipt["runs"]) == 43 and receipt["stop_reason"] == "sources_exhausted"
    query = next(block for block in receipt["runs"][19]["blocks"] if block["id"] == "query")
    witness = json.loads((CASE / "assets/arrival_lead_holdout_witnesses.json").read_bytes())
    audit = audit_conveyor_witnesses(
        receipt,
        witness,
        "arrival_witness",
        offset_id="arrival_offset",
        window_id="earlier_window",
        maximum_trigger_error_counts=1,
        query_id="query",
    )
    assert audit["prediction_passed"]
    reported = audit["window"]["encoder_queries"]
    assert reported["issues"] == []
    first, second = audit["window"]["witnesses"]
    assert second["status"] == "verified" and second["query_count"] == 329
    assert "preceding_query_gap" not in second
    if case == "irregular":
        assert audit["passed"] and first["trigger_error_counts"] == 0
        assert query["emitted"]["value"] == 1 and query["outputs"]["value"] == 294
        assert reported["matched_readings"] == 43 and reported["gaps"] == []
    else:
        assert not audit["passed"] and first["status"] == "received_late"
        assert first["observed_encoder_count"] == 298
        assert query["outputs"]["report"]["status"] == "missing_reading"
        assert query["emitted"]["value"] == query["emitted"]["ticket"] == 0
        assert reported["matched_readings"] == 42
        [gap] = reported["gaps"]
        assert first["preceding_query_gap"] == gap
        assert (gap["first_cycle"], gap["last_cycle"], gap["missing_cycles"]) == (20, 20, 1)
        assert (gap["before"]["cycle"], gap["before"]["encoder_count"]) == (19, 293)
        assert (gap["after"]["cycle"], gap["after"]["encoder_count"]) == (21, 298)


def test_query_gap_requires_fresh_evidence_on_the_window():
    with ProjectSession.open(CASE / "conveyor_encoder_queries_missing_sample.json") as session:
        receipt = session.run(all_images=True)
    window = next(row for row in receipt["runs"][18]["blocks"] if row["id"] == "earlier_window")
    window["emitted"]["report"] = 0
    witness = json.loads((CASE / "assets/arrival_lead_holdout_witnesses.json").read_bytes())
    audit = audit_conveyor_witnesses(
        receipt,
        witness,
        "arrival_witness",
        offset_id="arrival_offset",
        window_id="earlier_window",
        maximum_trigger_error_counts=1,
        query_id="query",
    )
    trace = audit["window"]["encoder_queries"]
    assert trace["issues"] == [{"cycle": 19, "code": "encoder_query_not_observed"}]
    [gap] = trace["gaps"]
    assert gap["before"] is None
    assert gap["after"]["encoder_count"] == 298
    assert "preceding_query_gap" not in audit["window"]["witnesses"][0]


def test_consecutive_and_edge_query_gaps_keep_their_known_bounds():
    left = {"cycle": 2, "encoder_count": 24}
    right = {"cycle": 5, "encoder_count": 31}
    gaps = _missing_ranges(["missing", left, "missing", "missing", right, "missing"])
    assert [(g["first_cycle"], g["last_cycle"], g["missing_cycles"]) for g in gaps] == [
        (1, 1, 1),
        (3, 4, 2),
        (6, 6, 1),
    ]
    assert [(g["before"], g["after"]) for g in gaps] == [(None, left), (left, right), (right, None)]
