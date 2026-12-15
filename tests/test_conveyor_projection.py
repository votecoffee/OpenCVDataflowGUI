"""Projection uses query tickets and the last actual observation's travel horizon."""

from pathlib import Path
from shutil import copytree

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.conveyor_projection import ProjectConveyorTracks
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.poses import local_offset, make_pose
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)


def snapshot(count, ticket, *, modulus=0, observed=None, missing=False):
    size = [48, 30]
    context = {"ticket": ticket, "spatial": frame(size, "conveyor_camera")}
    items = (
        []
        if missing
        else [
            {
                "track_id": "part-1",
                "pose": make_pose(local_offset(46, 15, 0), size, context),
                "last_observed_encoder": count if observed is None else observed,
            }
        ]
    )
    return ValuePacket(
        {
            "model": "conveyor_tracks_v1",
            "count": len(items),
            "items": items,
            "encoder_reference": {
                "count": count,
                "counter_modulus": modulus,
                "pixels_per_count": [2.0, 0.0],
                "image_size": size,
            },
        },
        context,
    )


def test_queries_use_their_own_ticket_and_precise_count_difference():
    projector = ProjectConveyorTracks()
    clock = TicketClock()
    camera = clock.issue("camera")
    anchor = 2**60
    response = projector.execute({"tracks": snapshot(anchor, camera)})
    assert response and response.outputs["projection"] is NO_VALUE
    assert projector.state == "waiting"
    query = clock.issue("encoder")
    result = projector.execute({"encoder": ValuePacket(anchor + 1, {"ticket": query})})
    assert result and result.passed, projector.error
    point = result.outputs["projection"]["items"][0]
    assert point["pose"]["origin"] == [48, 15]
    assert point["pose"]["predicted"] and not point["observed"] and not point["in_frame"]
    assert point["pose"]["target_payload"]["spatial"]["root_id"] == "conveyor_camera"
    assert result.payloads["projection"]["ticket"] == query
    assert result.outputs["projection"]["pixels_per_count"] == [2, 0]
    assert result.outputs["report"]["source_capture_ticket"] == camera
    assert "Conveyor projection" in result.graphics

    reverse = projector.execute({"encoder": ValuePacket(anchor - 2, {"ticket": query})})
    assert reverse.outputs["projection"]["items"][0]["pose"]["origin"] == [42, 15]


def test_fresh_predictions_do_not_extend_the_last_observation_horizon():
    projector = ProjectConveyorTracks(parameters={"maximum_travel_pixels": 12})
    clock = TicketClock()
    result = projector.execute(
        {"tracks": snapshot(108, clock.issue("camera"), observed=100), "encoder": 109}
    )
    assert result and result.passed
    assert result.outputs["projection"]["count"] == 0
    assert result.outputs["report"]["expired_tracks"] == ["part-1"]

    too_far = projector.execute({"encoder": 115})
    assert too_far and not too_far.passed and too_far.outputs["projection"] is NO_VALUE
    assert too_far.outputs["report"]["status"] == "query_outside_horizon"


def test_empty_and_reset_events_replace_old_predictions():
    projector = ProjectConveyorTracks()
    clock = TicketClock()
    assert (
        projector.execute({"tracks": snapshot(101, clock.issue("camera")), "encoder": 102}).outputs[
            "projection"
        ]["count"]
        == 1
    )
    assert (
        projector.execute(
            {"tracks": snapshot(105, clock.issue("camera"), missing=True), "encoder": 106}
        ).outputs["projection"]["count"]
        == 0
    )
    res = projector.execute({"reset": True, "encoder": 107})
    assert res.outputs["projection"] is NO_VALUE
    assert res.outputs["report"]["status"] == "waiting_for_tracks"


def test_wrapped_snapshot_is_rejected():
    projector = ProjectConveyorTracks()
    clock = TicketClock()
    result = projector.execute({"tracks": snapshot(101, clock.issue("camera"), modulus=256)})
    assert result is None
    assert "unwrapped encoder mode" in projector.error
    assert not projector.current_emissions


def test_delayed_snapshot_cannot_replace_a_newer_capture_on_the_same_clock():
    projector = ProjectConveyorTracks()
    clock = TicketClock()
    newer = snapshot(106, clock.issue("camera"))
    older = snapshot(104, clock.issue("camera"))
    newer.payload["capture_time"] = {"clock": "camera_clock", "timestamp_ns": 210}
    older.payload["capture_time"] = {"clock": "camera_clock", "timestamp_ns": 200}
    assert projector.execute({"tracks": newer}).passed
    rejected = projector.execute({"tracks": older, "encoder": 107})
    assert rejected and not rejected.passed
    assert rejected.outputs["report"]["status"] == "older_snapshot"
    projected = projector.execute({"encoder": 107})
    assert projected.outputs["report"]["anchor_encoder"] == 106


def test_prediction_replays_with_separate_query_after_a_camera_gap(tmp_path):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "saved.json"
    with ProjectSession.open(case / "conveyor_projection_replay.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        blocks = graph.blocks
        ids = None
        for index in range(15):
            graph.run()
            projector = blocks["project"]
            assert projector.last_result and projector.last_result.passed, projector.error
            result = projector.last_result.outputs
            tracks, report = result["projection"]["items"], result["report"]
            if index == 0:
                ids = [track["track_id"] for track in tracks]
                assert len(ids) == 2
            if index <= 12:
                assert [track["track_id"] for track in tracks] == ids
            if index == 7:
                assert not blocks["track"].current_emissions
                assert report["source_capture_ticket"]["value"] == "frame_06.png"
                assert report["displacement_pixels"] == [9, 0]
            if index == 12:
                assert not tracks[1]["in_frame"]
                assert tracks[1]["pose"]["origin"][0] > 139
            if index >= 13:
                assert report["expired_tracks"] == [ids[1]]
                assert len(tracks) == 1
        assert graph.sources_exhausted()
