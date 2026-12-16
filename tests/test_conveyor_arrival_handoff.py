"""Verify arrival handoff through the serial graph and a saved replay."""

import csv
import json
from pathlib import Path

import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.payloads import ValuePacket
from opencv_dataflow.runner import describe, select_emission_ports
from opencv_dataflow.tickets import ticket_key

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)


@pytest.mark.parametrize("mixed_query", [False, True])
def test_two_arrivals_share_the_query_but_get_distinct_records(tmp_path, mixed_query):
    output = tmp_path / "arrivals.csv"
    with ProjectSession(directory=tmp_path) as session:
        graph = session.graph
        unpack = graph.add(session.registry.create("sequence.unpack_conveyor_arrivals"))
        sink = graph.add(
            session.registry.create("output.results", parameters={"path": str(output)})
        )
        graph.connect(unpack.id, "arrival", sink.id, "data")
        query = graph.clock.issue("query")
        other = graph.clock.issue("query") if mixed_query else query
        captures = [graph.clock.issue("camera") for _ in range(2)]
        count = 2**60 + 17
        rows = [
            {
                "track_id": track,
                "crossing_encoder_count": count - 3,
                "arrival_encoder_count": count,
                "window_query_count": count,
                "window_query_ticket": ticket,
                "source_capture_after": capture,
                "point_pixels": [105.0, y],
            }
            for track, ticket, capture, y in zip(
                ("left", "right"), (query, other), captures, (25.5, 62.5), strict=True
            )
        ]
        batch = {
            "model": "conveyor_due_arrivals_v1",
            "encoder_count": count,
            "count": 2,
            "items": rows,
        }
        graph.run(injected={(unpack.id, "due"): ValuePacket(batch, {"ticket": query})})
        packets = unpack.current_emissions.get("arrival", [])
        if mixed_query:
            assert unpack.state == "error" and not packets and not output.exists()
            return
        assert unpack.state == sink.state == "pass"
        assert unpack.last_result.outputs["count"] == 2
        assert [packet.value["track_id"] for packet in packets] == ["left", "right"]
        assert len({ticket_key(packet.payload["ticket"]) for packet in packets}) == 2
        for packet, source in zip(packets, rows, strict=True):
            assert packet.payload["parent_ticket"] == query
            assert packet.value["arrival_ticket"] == packet.payload["ticket"]
            assert {key: packet.value[key] for key in source} == source
        capture = select_emission_ports(graph, [f"{unpack.id}:arrival"])
        record = describe(graph, capture=capture)[0]
        captured = record["emission_packets"]["arrival"]
        assert [packet["value"] for packet in captured] == [packet.value for packet in packets]
        assert [packet["payload"]["parent_ticket"] for packet in captured] == [query, query]
        assert [packet["payload"]["ticket"] for packet in captured] == [
            packet.payload["ticket"] for packet in packets
        ]
        assert len(captured) == record["emitted"]["arrival"] == 2
        graph.run()
        assert describe(graph, capture=capture)[0]["emission_packets"]["arrival"] == []
    with output.open(encoding="utf-8", newline="") as stream:
        assert [json.loads(row["payload"]) for row in csv.DictReader(stream)] == [
            packet.value for packet in packets
        ]


@pytest.mark.parametrize("log", ["irregular", "missing_sample"])
def test_saved_arrival_handoff_routes_fresh_ticketed_records(log):
    with ProjectSession.open(CASE / "conveyor_arrival_handoff_replay.json") as session:
        session.graph.blocks["query"].parameters["path"] = f"assets/encoder_queries_{log}.json"
        receipt = session.run(all_images=True)
    assert receipt["stop_reason"] == "sources_exhausted" and len(receipt["runs"]) == 43
    routed = []
    for run in receipt["runs"]:
        byid = {row["id"]: row for row in run["blocks"]}
        unpack = byid["arrival_records"]
        route = byid["arrival_route"]
        if unpack["emitted"].get("arrival"):
            [port] = [name for name, count in route["emitted"].items() if count]
            record = unpack["outputs"]["arrival"]
            assert route["outputs"][port] == record
            assert route["payloads"][port]["ticket"] == record["arrival_ticket"]
            assert record["qualification"]["offset_counts"] == 3
            assert record["window_query_ticket"]["source"] == "query"
            routed.append(
                (port, record["window_query_count"], record["source_capture_after"]["value"])
            )
    if log == "irregular":
        assert routed == [
            ("default", 294, "lead_holdout_frame_06.png"),
            ("case_1", 329, "lead_holdout_frame_12.png"),
        ]
    else:
        assert routed == []
