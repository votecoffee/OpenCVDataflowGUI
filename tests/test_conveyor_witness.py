"""Check independently paired conveyor witnesses and their portable replay."""

from copy import deepcopy
from pathlib import Path
from shutil import copytree

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.conveyor_witness import VerifyConveyorCrossings
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)
DIRECTION = "positive_to_negative"
SIZE = [140, 90]
LINE = [[141, 48], [141, 78]]
SPATIAL = frame(SIZE, "frames:image")
LARGE_COUNT = 2**60


def example_inputs():
    clock = TicketClock()
    ticket = clock.issue("query")
    capture = clock.issue("frames", "external", "fixture.png")
    event = {
        "track_id": "part",
        "source_capture_after": capture,
        "query_ticket_after": ticket,
        "direction": DIRECTION,
        "crossing_encoder_count": LARGE_COUNT + 7,
        "point_pixels": [141, 62.5],
    }
    return {
        "crossings": ValuePacket(
            {
                "model": "conveyor_crossings_v1",
                "image_size": SIZE,
                "line": LINE,
                "count": 1,
                "items": [event],
            },
            {"spatial": SPATIAL, "ticket": ticket},
        ),
        "witnesses": {
            "schema": "conveyor_crossing_witness_v1",
            "run_id": "independent_fixture",
            "spatial": deepcopy(SPATIAL),
            "line": deepcopy(LINE),
            "witnesses": [
                {
                    "id": "edge_1",
                    "capture": {"source": "frames", "kind": "string", "value": "fixture.png"},
                    "direction": DIRECTION,
                    "encoder_count": LARGE_COUNT + 5,
                },
            ],
        },
    }


def test_exact_signed_error_at_threshold_and_witness_is_used_once():
    block = VerifyConveyorCrossings()
    inputs = example_inputs()
    result = block.execute(inputs)
    assert result.passed
    row = result.outputs["report"]["rows"][0]
    assert row["error_counts"] == -2
    assert row["witness_encoder_count"] == LARGE_COUNT + 5
    assert row["predicted_encoder_count"] == LARGE_COUNT + 7
    assert result.outputs["verified"]["items"][0]["witness_id"] == "edge_1"
    assert result.payloads["verified"]["ticket"] == inputs["crossings"].payload["ticket"]

    repeated = block.execute(inputs)
    assert not repeated.passed
    assert repeated.outputs["verified"] is NO_VALUE
    assert repeated.outputs["report"]["failed_checks"] == ["conveyor_witness_pair_already_used"]
    block.reset_runtime()
    assert block.execute(inputs).passed


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("direction", "conveyor_witness_direction_mismatch"),
        ("different_line", "conveyor_witness_line_or_frame_mismatch"),
        ("different_camera_grid", "conveyor_witness_line_or_frame_mismatch"),
        ("same_count_wrong_capture", "conveyor_witness_missing_pair"),
        ("ambiguous_prediction", "conveyor_witness_ambiguous_pair"),
    ],
)
def test_witness_guards_reject_wrong_or_ambiguous_pairs(change, reason):
    inputs = example_inputs()
    record = inputs["witnesses"]
    rows = record["witnesses"]
    batch = inputs["crossings"].value
    if change == "direction":
        rows[0]["direction"] = "negative_to_positive"
    elif change == "different_line":
        record["line"][1][1] += 1
    elif change == "different_camera_grid":
        record["spatial"]["root_id"] = "other_camera:image"
    elif change == "same_count_wrong_capture":
        rows[0]["encoder_count"] = LARGE_COUNT + 7
        rows[0]["capture"]["value"] = "another_part.png"
    else:
        batch["items"].append({**batch["items"][0], "track_id": "second_part"})
        batch["count"] = 2
    result = VerifyConveyorCrossings().execute(inputs)
    assert not result.passed
    assert result.outputs["verified"] is NO_VALUE
    assert result.outputs["report"]["failed_checks"] == [reason]


def test_relocated_saved_witness_replay_exposes_late_sensor_reading(tmp_path):
    case = tmp_path / "relocated"
    copytree(CASE, case)
    saved = tmp_path / "saved.json"
    with ProjectSession.open(case / "conveyor_verified_crossing_replay.json") as session:
        session.save(saved)
    for recording, error in (("nominal", 0), ("late", 7)):
        with ProjectSession.open(saved) as session:
            graph = session.graph
            assert validate_graph(graph)["valid"]
            witness = graph.blocks["witness"]
            if recording == "late":
                witness.parameters["path"] = str(case / "assets/downstream_witness_late.json")
            verified, reports, mapped = [], [], []
            for _ in range(15):
                graph.run()
                verified.extend(witness.current_emissions.get("verified", ()))
                reports.extend(witness.current_emissions.get("report", ()))
                mapped.extend(graph.blocks["belt_crossings"].current_emissions.get("mapped", ()))
            assert graph.sources_exhausted()
            assert len(mapped) == len(reports) == 1
            report = reports[0].value
            row = report["rows"][0]
            assert row["predicted_encoder_count"] == 326
            assert row.get("witness_encoder_count") == 326 + error, row
            assert row["error_counts"] == error
            assert row["capture"]["value"] == "frame_12.png"
            if recording == "nominal":
                assert len(verified) == 1
                assert verified[0].payload["ticket"] == mapped[0].payload["ticket"]
                assert report["status"] == "verified"
            else:
                assert not verified
                assert report["status"] == "held"
                assert row["reason"] == "conveyor_witness_error_exceeded"
