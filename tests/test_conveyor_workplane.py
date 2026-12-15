"""Domain guards, ticket provenance, and saved belt-coordinate replay."""

from pathlib import Path
from shutil import copytree

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.conveyor_workplane import MapConveyorCrossings
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)
SIZE = [140, 90]
PROFILE = {
    "model": "planar_homography_v1",
    "pixel_to_physical": [[0.5, 0, -10], [0, 0.5, -5], [0, 0, 1]],
    "units": "mm",
    "rms_error": 0.12,
    "image_size": SIZE,
    "origin_pixel": [20, 10],
}


def sample(block, points, *, profile=PROFILE, profile_frame="belt"):
    clock = TicketClock()
    before, after = clock.issue("encoder"), clock.issue("encoder")
    camera = clock.issue("camera", "external", "fixture.png")
    events = [
        {
            "track_id": f"part_{i}",
            "point_pixels": point,
            "direction": "positive_to_negative",
            "crossing_encoder_count": 326,
            "query_ticket_before": before,
            "query_ticket_after": after,
            "source_capture_after": camera,
            "predicted": True,
        }
        for i, point in enumerate(points)
    ]
    profile_payload = {"ticket": clock.issue("calibration")}
    if profile_frame is not None:
        profile_payload["spatial"] = frame(profile["image_size"], profile_frame)
    result = block.execute(
        {
            "crossings": ValuePacket(
                {
                    "model": "conveyor_crossings_v1",
                    "image_size": SIZE,
                    "count": len(events),
                    "items": events,
                },
                {"ticket": after, "spatial": frame(SIZE, "belt")},
            ),
            "mapping": ValuePacket(profile, profile_payload),
        }
    )
    return result, events


def test_mixed_batch_uses_calibrated_pixels_and_keeps_query_ticket():
    result, events = sample(MapConveyorCrossings(), [[30, 24], [141, 62.5], None])
    assert result.passed
    mapped = result.outputs["mapped"]
    report = result.outputs["report"]
    assert mapped["plane_frame"] == "conveyor_belt"
    assert mapped["units"] == "mm"
    assert mapped["items"] == [{**events[0], "point_physical": [5, 7]}]
    assert result.payloads["mapped"]["ticket"] == events[0]["query_ticket_after"]
    assert "spatial" not in result.payloads["mapped"]
    assert report["status"] == "partial"
    assert report["qualified_bounds"] == [0, 0, 139, 89]
    assert report["withheld"] == [
        {**events[1], "reason": "outside_qualified_bounds"},
        {**events[2], "reason": "invalid_pixel_point"},
    ]


@pytest.mark.parametrize(
    ("parameters", "profile_patch", "profile_frame", "reason"),
    [
        ({}, {}, None, "conveyor_plane_grid_or_mapping"),
        ({}, {}, "other_camera", "conveyor_plane_grid_or_mapping"),
        ({}, {"units": None}, "belt", "conveyor_plane_grid_or_mapping"),
        (
            {"registration": "fixed_grid"},
            {"image_size": [280, 180]},
            None,
            "conveyor_plane_grid_or_mapping",
        ),
        ({"maximum_rms": 0.1}, {}, "belt", "conveyor_plane_rms_exceeds_limit"),
        (
            {"qualified_bounds": [0, 0, 150, 89]},
            {"pixel_to_physical": [[0.5, 0, -10], [0, 0.5, -5], [-0.007, 0, 1]]},
            "belt",
            "conveyor_plane_horizon",
        ),
    ],
)
def test_incompatible_calibration_holds_crossings(parameters, profile_patch, profile_frame, reason):
    result, events = sample(
        MapConveyorCrossings(parameters=parameters),
        [[134, 32]],
        profile={**PROFILE, **profile_patch},
        profile_frame=profile_frame,
    )
    assert not result.passed
    assert result.outputs["mapped"] is NO_VALUE
    assert result.outputs["report"]["reason"] == reason
    assert result.outputs["report"]["withheld"] == [{**events[0], "reason": reason}]


@pytest.mark.parametrize(
    ("profile_frame", "same_ticket", "reason"),
    [
        ("camera:image", True, None),
        ("another_camera:image", True, "conveyor_plane_grid_or_mapping"),
        ("camera:image", False, "conveyor_plane_arrival_ticket_mismatch"),
    ],
)
def test_due_arrival_maps_its_camera_grid_and_keeps_child_ticket(
    profile_frame, same_ticket, reason
):
    clock = TicketClock()
    ticket, parent, camera = clock.issue("arrival"), clock.issue("query"), clock.issue("camera")
    row = {
        "model": "conveyor_due_arrival_v1",
        "track_id": "part",
        "arrival_ticket": ticket,
        "window_query_ticket": parent,
        "source_capture_after": camera,
        "camera_spatial": frame(SIZE, "camera:image"),
        "point_pixels": [30, 24],
        "arrival_encoder_count": 329,
    }
    incoming = ticket if same_ticket else clock.issue("arrival")
    mapper = MapConveyorCrossings()
    result = mapper.execute(
        {
            "crossings": ValuePacket(row, {"ticket": incoming, "parent_ticket": parent}),
            "mapping": ValuePacket(PROFILE, {"spatial": frame(SIZE, profile_frame)}),
        }
    )
    if reason is not None:
        assert not result.passed
        assert result.outputs["mapped"] is NO_VALUE
        assert result.outputs["report"]["reason"] == reason
        return
    assert result.passed
    assert result.outputs["mapped"] == {
        **row,
        "model": "conveyor_plane_arrival_v1",
        "point_physical": [5, 7],
        "plane_frame": "conveyor_belt",
        "units": "mm",
    }
    assert result.payloads["mapped"]["ticket"] == ticket
    assert result.payloads["mapped"]["parent_ticket"] == parent
    assert "spatial" not in result.payloads["mapped"]


def test_saved_belt_crossing_maps_only_the_new_event_and_holds_by_default(tmp_path):
    case = tmp_path / "relocated"
    copytree(CASE, case)
    saved = tmp_path / "saved.json"
    with ProjectSession.open(case / "conveyor_belt_plane_replay.json") as session:
        session.save(saved)

    for bounds in ([0, 0, 150, 89], []):
        emissions, reports = [], []
        with ProjectSession.open(saved) as session:
            graph = session.graph
            assert validate_graph(graph)["valid"]
            block = graph.blocks["belt_crossings"]
            block.parameters["qualified_bounds"] = bounds
            for _ in range(15):
                graph.run()
                emissions.extend(block.current_emissions.get("mapped", ()))
                reports.extend(block.current_emissions.get("report", ()))
            assert graph.sources_exhausted()
            assert not block.current_emissions.get("mapped")
            assert len(reports) == 1
            assert reports[0].value["status"] == ("mapped" if bounds else "held")
            if bounds:
                assert len(emissions) == 1
                packet = emissions[0]
                event = packet.value["items"][0]
                assert event["point_pixels"] == [141, 62.5]
                assert event["point_physical"] == [60.5, 26.25]
                assert event["crossing_encoder_count"] == 326
                assert packet.payload["ticket"] == event["query_ticket_after"]
                assert event["source_capture_after"]["value"] == "frame_12.png"
            else:
                assert not emissions
                assert reports[0].value["withheld"][0]["reason"] == "outside_qualified_bounds"


def test_saved_arrival_plane_replay_keeps_tickets_and_withholds_outside_the_lane():
    with ProjectSession.open(CASE / "conveyor_arrival_plane_replay.json") as session:
        receipt = session.run(all_images=True)
    assert receipt["complete"] and receipt["stop_reason"] == "sources_exhausted"
    full, lower, withheld = [], [], []
    for run in receipt["runs"]:
        records = {row["id"]: row for row in run["blocks"]}
        for name, values in [("map_both_lanes", full), ("map_lower_lane", lower)]:
            block = records[name]
            if block["emitted"].get("mapped"):
                row = block["outputs"]["mapped"]
                assert row["arrival_ticket"] == block["payloads"]["mapped"]["ticket"]
                assert row["window_query_ticket"] == block["payloads"]["mapped"]["parent_ticket"]
                values.append((row["window_query_count"], row["point_physical"]))
            elif block["emitted"].get("report") and block["outputs"]["report"]["status"] == "held":
                [row] = block["outputs"]["report"]["withheld"]
                withheld.append((row["window_query_count"], row["reason"]))
    assert full == [(294, [42.5, 26.25]), (329, [42.5, 9.75])]
    assert lower == [(294, [42.5, 26.25])]
    assert withheld == [(329, "outside_qualified_bounds")]
