"""Check repeated, late, skipped and due arrivals on encoder replay."""

from pathlib import Path
from shutil import copytree

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.conveyor_arrival_window import ConveyorArrivalWindow
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)


def query(clock, count, source="encoder"):
    return ValuePacket(count, {"ticket": clock.issue(source)})


def arrivals(reading, *pairs):
    return {
        "model": "conveyor_arrivals_v1",
        "count": len(pairs),
        "items": [
            {
                "track_id": name,
                "crossing_encoder_count": target - 3,
                "arrival_encoder_count": target,
                "query_ticket_after": reading.payload["ticket"],
            }
            for name, target in pairs
        ],
        "qualification": {"offset_counts": 3},
    }


@pytest.mark.parametrize(("direction", "sign"), [("increasing", 1), ("decreasing", -1)])
def test_arrival_waits_for_fresh_query_and_emits_once(direction, sign):
    clock = TicketClock()
    block = ConveyorArrivalWindow(parameters={"encoder_direction": direction})
    target = 2**60 + 5
    before = query(clock, target - 2 * sign)
    block.execute({"encoder": before})
    incoming = arrivals(before, ("part", target))
    queued = block.execute({"arrivals": incoming})
    assert queued.outputs["due"] is NO_VALUE
    assert queued.outputs["report"]["pending"] == [
        {"track_id": "part", "arrival_encoder_count": target}
    ]

    boundary = query(clock, target - sign)
    result = block.execute({"encoder": boundary})
    [due] = result.outputs["due"]["items"]
    assert due["arrival_encoder_count"] == target
    assert due["window_query_count"] == target - sign
    assert due["window_query_ticket"] == boundary.payload["ticket"]
    assert due["qualification"] == incoming["qualification"]
    assert result.payloads["due"]["ticket"] == boundary.payload["ticket"]

    repeated = block.execute({"encoder": query(clock, target), "arrivals": incoming})
    assert repeated.outputs["due"] is NO_VALUE
    assert repeated.outputs["report"]["due_total"] == 1


def test_late_and_skipped_windows_keep_distinct_reasons():
    clock = TicketClock()
    block = ConveyorArrivalWindow()
    before = query(clock, 20)
    block.execute({"encoder": before, "arrivals": arrivals(before, ("queued", 25))})
    after = query(clock, 29)
    result = block.execute({"encoder": after, "arrivals": arrivals(after, ("late", 26))})
    assert result.outputs["due"] is NO_VALUE
    assert {row["track_id"]: row["reason"] for row in result.outputs["report"]["missed"]} == {
        "queued": "window_skipped",
        "late": "received_late",
    }
    assert result.outputs["report"]["missed_total"] == 2


def test_encoder_reverse_or_source_change_holds_until_reset():
    clock = TicketClock()
    block = ConveyorArrivalWindow()
    before = query(clock, 20)
    block.execute({"encoder": before, "arrivals": arrivals(before, ("queued", 25))})
    reverse = block.execute({"encoder": query(clock, 19)})
    assert reverse.outputs["report"]["reason"] == "encoder_reversed"
    assert block.execute({"encoder": query(clock, 25)}).outputs["due"] is NO_VALUE

    reset = block.execute({"encoder": query(clock, 10), "reset": True})
    assert reset.passed and reset.outputs["report"]["pending"] == []
    changed = block.execute({"encoder": query(clock, 11, source="other_encoder")})
    assert changed.outputs["report"]["reason"] == "encoder_stream_changed"


def test_capacity_and_conflict_leave_the_pending_arrival_intact():
    clock = TicketClock()
    block = ConveyorArrivalWindow(parameters={"maximum_arrivals": 1})
    before = query(clock, 20)
    block.execute({"encoder": before, "arrivals": arrivals(before, ("part", 25))})
    full = block.execute({"arrivals": arrivals(before, ("extra", 26))})
    assert full.outputs["report"]["reason"] == "arrival_history_full"
    conflict = block.execute({"arrivals": arrivals(before, ("part", 26))})
    assert conflict.outputs["report"]["reason"] == "arrival_count_conflict"
    [due] = block.execute({"encoder": query(clock, 26)}).outputs["due"]["items"]
    assert due["arrival_encoder_count"] == 25


def test_saved_window_replay_preserves_the_due_and_skipped_arrivals(tmp_path):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "window.json"
    with ProjectSession.open(case / "conveyor_arrival_window_replay.json") as session:
        session.save(saved)
    due, missed = [], []
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        window = graph.blocks["arrival_window"]
        for _ in range(15):
            graph.run()
            for packet in window.current_emissions.get("due", ()):
                due.extend(packet.value["items"])
            for packet in window.current_emissions.get("report", ()):
                assert packet.value["status"] != "held"
                missed.extend(packet.value["missed"])
        assert graph.sources_exhausted()

    [hit] = due
    [skip] = missed
    assert hit["arrival_encoder_count"] == hit["window_query_count"] == 327
    assert skip["arrival_encoder_count"] == 287 and skip["reason"] == "window_skipped"
