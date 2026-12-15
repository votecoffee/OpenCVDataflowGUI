"""Direction, finite-line geometry, query provenance and crossing replay."""

from pathlib import Path
from shutil import copytree

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.conveyor_crossing import ConveyorLineCrossings
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.poses import local_offset, make_pose
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)


def block(**parameters):
    return ConveyorLineCrossings(
        parameters={"line_start": [10, 0], "line_end": [10, 10], **parameters}
    )


def data(clock, count, points, camera="frame.png", root="camera", vector=None):
    size = [48, 40]
    ticket = clock.issue("encoder")
    capture = clock.issue("camera", "external", camera)
    spatial = frame(size, root)
    items = [
        {
            "track_id": key,
            "pose": make_pose(local_offset(*point, 0), size, {"spatial": spatial}),
            "in_frame": True,
        }
        for key, point in points.items()
    ]
    return {
        "projection": ValuePacket(
            {
                "model": "conveyor_projection_v1",
                "image_size": size,
                "count": len(items),
                "items": items,
                "query_encoder": count,
                "source_capture_ticket": capture,
                **({"pixels_per_count": vector} if vector is not None else {}),
            },
            {"ticket": ticket, "spatial": spatial},
        )
    }


def test_deadband_confirms_direction_and_preserves_large_count_and_query_provenance():
    monitor = block(direction="either")
    clock = TicketClock()
    first = data(clock, 2**60, {"part": (8, 5)}, "before.png")
    assert monitor.execute(first).outputs["crossings"] is NO_VALUE
    near = data(clock, 2**60 + 2, {"part": (10.2, 5)}, "near.png")
    waiting = monitor.execute(near)
    assert waiting.outputs["crossings"] is NO_VALUE
    [diagnostic] = waiting.outputs["report"]["diagnostics"]
    assert diagnostic["reason"] == "crossing_waiting_in_deadband"
    assert diagnostic["encoder_after"] == 2**60 + 2
    assert diagnostic["source_capture_after"]["value"] == "near.png"
    assert diagnostic["query_ticket_after"] == near["projection"].payload["ticket"]
    assert diagnostic["signed_distance_after_pixels"] == pytest.approx(-0.2)
    end = data(clock, 2**60 + 4, {"part": (12, 5)}, "after.png")
    result = monitor.execute(end)
    assert result and result.passed
    event = result.outputs["crossings"]["items"][0]
    assert event["point_pixels"] == [10, 5]
    assert event["bracket_basis"] == "projected_samples"
    assert event["crossing_encoder_count"] == 2**60 + 2
    assert event["direction"] == "positive_to_negative"
    assert event["source_capture_before"]["value"] == "before.png"
    assert event["source_capture_after"]["value"] == "after.png"
    assert event["query_ticket_before"] == first["projection"].payload["ticket"]
    assert event["query_ticket_after"] == result.payloads["crossings"]["ticket"]
    assert "Inspection line" in result.graphics
    for count, point in [(2**60 + 5, (8, 5)), (2**60 + 7, (12, 5))]:
        backwards_or_repeat = monitor.execute(data(clock, count, {"part": point}))
        assert backwards_or_repeat.outputs["crossings"] is NO_VALUE
        assert backwards_or_repeat.outputs["report"]["total_crossings"] == 1


@pytest.mark.parametrize(
    ("direction", "start", "end", "reason"),
    [
        ("positive_to_negative", (8, 11), (12, 11), "intersection_outside_segment"),
        ("negative_to_positive", (8, 5), (12, 5), "direction_filtered"),
    ],
)
def test_finite_segment_and_direction_filter(direction, start, end, reason):
    monitor = block(direction=direction)
    clock = TicketClock()
    monitor.execute(data(clock, 100, {"part": start}))
    result = monitor.execute(data(clock, 104, {"part": end}))
    assert result and result.passed
    assert result.outputs["crossings"] is NO_VALUE
    assert result.outputs["report"]["total_crossings"] == 0
    assert [row["reason"] for row in result.outputs["report"]["diagnostics"]] == [reason]


def test_unqualified_brackets_and_missing_tracks_cannot_bridge_a_crossing():
    monitor = block(maximum_bracket_counts=5)
    clock = TicketClock()
    monitor.execute(data(clock, 100, {"part": (8, 5), "also": (8, 6)}))
    after = data(clock, 106, {"part": (12, 5)}, "after.png")
    result = monitor.execute(after)
    report = result.outputs["report"]
    assert report["skipped_encoder_brackets"] == 1
    missing, wide = report["diagnostics"]
    assert (missing["reason"], missing["track_id"]) == ("track_missing", "also")
    assert (wide["reason"], wide["track_id"]) == ("bracket_too_wide", "part")
    assert wide["bracket_counts"] == 6
    assert wide["maximum_bracket_counts"] == 5
    assert wide["query_ticket_after"] == after["projection"].payload["ticket"]
    assert wide["source_capture_after"]["value"] == "after.png"
    assert result.outputs["crossings"] is NO_VALUE
    # "also" reappears on the other side after a gap and only establishes a new baseline.
    result = monitor.execute(data(clock, 107, {"also": (12, 6)}))
    assert result.outputs["crossings"] is NO_VALUE
    monitor.execute(data(clock, 110, {"also": (8, 6)}))
    failure = {
        "model": "tool_outcome_v1",
        "passed": False,
        "chain_passed": False,
        "source": {"id": "project"},
    }
    held = monitor.execute({"projection_report": ValuePacket({}, {"outcome": failure})})
    assert not held.passed and held.outputs["report"]["status"] == "projection_failed"
    assert held.outputs["report"]["diagnostics"][0]["reason"] == "projection_unavailable"
    resumed = monitor.execute(data(clock, 114, {"also": (12, 6)}))
    assert resumed.outputs["crossings"] is NO_VALUE
    assert resumed.outputs["report"]["diagnostics"] == []


def test_camera_update_alone_does_not_confirm_a_crossing():
    monitor = block()
    clock = TicketClock()
    monitor.execute(data(clock, 100, {"part": (8, 5)}, "before.png", vector=[1, 0]))
    updated = monitor.execute(data(clock, 104, {"part": (15, 5)}, "after.png", vector=[1, 0]))
    assert updated.outputs["crossings"] is NO_VALUE
    [diagnostic] = updated.outputs["report"]["diagnostics"]
    assert diagnostic["reason"] == "encoder_motion_does_not_bracket"
    assert diagnostic["source_capture_after"]["value"] == "after.png"
    assert diagnostic["rewound_start_pixels"] == [11, 5]
    assert (
        monitor.execute(data(clock, 108, {"part": (19, 5)}, "after.png", vector=[1, 0])).outputs[
            "crossings"
        ]
        is NO_VALUE
    )


@pytest.mark.parametrize(("start_count", "end_count"), [(2**60, 2**60 + 4), (2**60, 2**60 - 4)])
def test_crossing_interpolates_along_the_current_motion_bracket(start_count, end_count):
    monitor = block()
    clock = TicketClock()
    step = 1 if end_count > start_count else -1
    monitor.execute(data(clock, start_count, {"part": (8, 5)}, "before.png", vector=[step, 0]))
    result = monitor.execute(
        data(clock, end_count, {"part": (13, 5)}, "after.png", vector=[step, 0])
    )
    [event] = result.outputs["crossings"]["items"]
    assert event["bracket_basis"] == "encoder_motion"
    assert event["bracket_start_pixels"] == [9, 5]
    assert event["point_pixels"] == [10, 5]
    assert event["crossing_encoder_count"] == start_count + step
    assert event["estimate_agreement"] == {
        "earlier_offset_counts": 2 * step,
        "current_offset_counts": step,
        "shift_counts": -step,
    }


@pytest.mark.parametrize(
    ("before_vector", "maximum_shift", "reason"),
    [
        ([1, 0], 0.5, "crossing_estimate_shift_exceeded"),
        ([0.25, 0], 2, "earlier_estimate_does_not_bracket"),
        (None, 2, "motion_estimate_unavailable"),
    ],
)
def test_optional_estimate_agreement_holds_unsupported_crossings(
    before_vector, maximum_shift, reason
):
    monitor = block(maximum_estimate_shift_counts=maximum_shift)
    clock = TicketClock()
    monitor.execute(data(clock, 100, {"part": (8, 5)}, "before.png", vector=before_vector))
    result = monitor.execute(data(clock, 104, {"part": (13, 5)}, "after.png", vector=[1, 0]))
    assert result.outputs["crossings"] is NO_VALUE
    [diagnostic] = result.outputs["report"]["diagnostics"]
    assert diagnostic["reason"] == reason
    assert diagnostic["estimate_agreement"]["current_offset_counts"] == 1
    assert diagnostic["maximum_estimate_shift_counts"] == maximum_shift


def test_repeated_encoder_count_and_changed_frame_cannot_bridge_a_crossing():
    monitor = block()
    clock = TicketClock()
    monitor.execute(data(clock, 100, {"part": (8, 5)}))
    unchanged = monitor.execute(data(clock, 100, {"part": (12, 5)}))
    assert unchanged.outputs["crossings"] is NO_VALUE
    assert [r["reason"] for r in unchanged.outputs["report"]["diagnostics"]] == [
        "encoder_count_unchanged"
    ]
    changed = monitor.execute(data(clock, 101, {"part": (8, 5)}, root="second_camera"))
    assert changed.outputs["crossings"] is NO_VALUE
    assert [r["reason"] for r in changed.outputs["report"]["diagnostics"]] == [
        "projection_grid_changed"
    ]


def test_history_capacity_holds_the_whole_batch_and_reset_restores_tracking():
    monitor = block(maximum_crossings=1)
    clock = TicketClock()
    monitor.execute(data(clock, 100, {"a": (8, 4), "b": (8, 6)}))
    full = monitor.execute(data(clock, 104, {"a": (12, 4), "b": (12, 6)}))
    assert full and not full.passed
    assert full.outputs["crossings"] is NO_VALUE
    assert full.outputs["report"]["status"] == "capacity"
    assert full.outputs["report"]["total_crossings"] == 0
    monitor.execute({"reset": True, **data(clock, 120, {"a": (8, 4)})})
    crossing = monitor.execute(data(clock, 124, {"a": (12, 4)}))
    assert crossing and crossing.passed and crossing.outputs["report"]["total_crossings"] == 1


def test_saved_conveyor_projection_emits_one_offscreen_crossing_after_save_as(tmp_path):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "reopened.json"
    with ProjectSession.open(case / "conveyor_crossing_replay.json") as session:
        session.save(saved)
    seen = []
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        monitor = graph.blocks["crossing"]
        for cycle in range(15):
            graph.run()
            assert monitor.last_result and monitor.last_result.passed, monitor.error
            events = monitor.current_emissions.get("crossings", [])
            if events:
                packet = events[0]
                event = packet.value["items"][0]
                assert event["query_ticket_after"] == packet.payload["ticket"]
                seen.append((cycle, event))
        assert graph.sources_exhausted()
        assert not monitor.current_emissions.get("crossings")
        assert monitor.last_result.outputs["report"]["last_crossings"] == [seen[0][1]]
    assert len(seen) == 1
    cycle, event = seen[0]
    assert cycle == 12
    assert event["point_pixels"] == [141, 62.5]
    assert event["bracket_basis"] == "encoder_motion"
    assert event["crossing_encoder_count"] == 326
    assert event["source_capture_after"]["value"] == "frame_12.png"


@pytest.mark.parametrize("shifted", [True, False])
def test_reanchored_camera_replay_controls_a_crossing_after_save_as(tmp_path, shifted):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "reopened.json"
    with ProjectSession.open(case / "conveyor_reanchored_crossing_replay.json") as session:
        if not shifted:
            session.graph.blocks["frames"].parameters["paths"][6] = "assets/frame_06.png"
        session.save(saved)

    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        monitor = graph.blocks["crossing"]
        events, reanchored = [], []
        for _ in range(15):
            graph.run()
            assert monitor.last_result and monitor.last_result.passed, monitor.error
            for packet in monitor.current_emissions.get("crossings", ()):
                events.extend(packet.value["items"])
            for packet in monitor.current_emissions.get("report", ()):
                reanchored.extend(
                    row
                    for row in packet.value["diagnostics"]
                    if row["reason"] == "encoder_motion_does_not_bracket"
                )
        assert graph.sources_exhausted()
        if shifted:
            assert not events
            [diagnostic] = reanchored
            assert diagnostic["encoder_before"] == 285
            assert diagnostic["encoder_after"] == 291
            assert diagnostic["source_capture_after"]["value"] == "frame_06.png"
            assert diagnostic["rewound_start_pixels"] == [105.5, 62.5]
        else:
            assert not reanchored
            [event] = events
            assert event["point_pixels"] == [102, 62.5]
            assert event["crossing_encoder_count"] == 286


@pytest.mark.parametrize("deadband", [0.5, 0.25])
def test_saved_crossing_agreement_replays_both_policies(tmp_path, deadband):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "reopened.json"
    with ProjectSession.open(case / "conveyor_crossing_agreement_replay.json") as session:
        for name in ("crossing", "agreement"):
            session.graph.blocks[name].parameters["deadband_pixels"] = deadband
        session.save(saved)

    events, holds, strict_events = [], [], []
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        for _ in range(15):
            graph.run()
            open_line = graph.blocks["crossing"]
            strict = graph.blocks["agreement"]
            assert open_line.last_result and open_line.last_result.passed, open_line.error
            assert strict.last_result and strict.last_result.passed, strict.error
            for packet in open_line.current_emissions.get("crossings", ()):
                events.extend(packet.value["items"])
            strict_events.extend(strict.current_emissions.get("crossings", ()))
            for packet in strict.current_emissions.get("report", ()):
                holds.extend(
                    row
                    for row in packet.value["diagnostics"]
                    if row["reason"] == "crossing_estimate_shift_exceeded"
                )
        assert graph.sources_exhausted()
    assert not strict_events
    [event] = events
    [hold] = holds
    expected = {"earlier_offset_counts": 5.5, "current_offset_counts": 0.5, "shift_counts": -5}
    assert event["point_pixels"] == [106, 62.5]
    assert event["crossing_encoder_count"] == 286
    assert event["estimate_agreement"] == pytest.approx(expected)
    assert hold["estimate_agreement"] == pytest.approx(expected)
    assert hold["maximum_estimate_shift_counts"] == 2
    assert hold["source_capture_after"]["value"] == "frame_06.png"
