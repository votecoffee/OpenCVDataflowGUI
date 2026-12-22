"""Exercise ranking, clearance and diagnostics of image-plane pick candidates."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.poses import local_offset, make_pose
from opencv_dataflow.tickets import TicketClock


def match(x, y, *, score=0.95, angle=0):
    return {"score": score, "pose": make_pose(local_offset(x, y, angle), [128, 96], {})}


def test_pick_selection_checks_neighbors_angle_occupancy_and_score():
    image = np.zeros((96, 128), np.uint8)
    occupancy = np.zeros_like(image)
    occupancy[63, 109] = 255
    occupancy[50, 20] = 255  # Occupied pixels within the selected part are expected.
    matches = [
        match(22, 50),
        match(55, 74),
        match(68, 74, score=0.2),
        match(100, 74, angle=90),
        match(100, 63),
    ]
    block = builtin_registry().create(
        "inspect.select_pick",
        parameters={
            "footprint": [-5, -5, 10, 10],
            "clearance": 4,
            "angle_tolerance": 10,
            "require_occupancy": True,
        },
    )
    result = block.execute({"image": image, "matches": matches, "occupancy": occupancy})
    assert result is not None, block.error
    candidates = result.outputs["candidates"]
    assert result.outputs["count"] == 1
    assert result.outputs["pose"]["origin"] == [22, 50]
    assert candidates[1]["blocking_indices"] == [2]
    assert "score_below_minimum" in candidates[2]["reasons"]
    assert "angle_out_of_range" in candidates[3]["reasons"]
    assert "occupancy_in_clearance" in candidates[4]["reasons"]
    assert candidates[0]["occupied_pixels"] == 0


def test_pick_selection_ranking_symmetry_and_no_pick():
    image = np.zeros((96, 128), np.uint8)
    matches = [match(24, 24, score=0.99), match(50, 64, angle=179), match(90, 64, angle=179)]
    block = builtin_registry().create(
        "inspect.select_pick",
        parameters={"footprint": [-4, -4, 8, 8], "angle_period": "180", "angle_tolerance": 2},
    )
    inputs = {
        "image": image,
        "matches": {"model": "pattern_matches_v1", "items": matches, "count": 3},
    }
    result = block.execute(inputs)
    assert result is not None, block.error
    assert result.outputs["selected"]["index"] == 1
    block.parameters["ranking"] = "score"
    assert block.execute(inputs).outputs["selected"]["index"] == 0
    block.parameters["clearance"] = 70
    failure = block.execute(inputs)
    assert failure is not None, block.error
    assert not failure.passed
    assert failure.outputs["selected"] is NO_VALUE
    assert failure.outputs["pose"] is NO_VALUE
    assert failure.fail_reasons[0]["code"] == "no_pick_candidate"


@pytest.mark.local_examples
def test_pick_project_runs_with_masked_downstream_part():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples/applications/conveyor_pick/conveyor_pick.json"
    )
    graph = Graph.load(path, builtin_registry())
    try:
        graph.run()
        result = graph.blocks["pick"].last_result
        assert result is not None, graph.blocks["pick"].error
        assert result.passed
        assert result.outputs["count"] == 24
        assert result.outputs["selected"]["pose"]["origin"][1] == 259.5
        rejected = [candidate for candidate in result.outputs["candidates"] if candidate["reasons"]]
        assert [candidate["reasons"] for candidate in rejected] == [["occupancy_in_clearance"]]
    finally:
        graph.close()


def test_pick_selection_emits_review_objects_without_changing_the_source():
    image = np.zeros((96, 128, 3), np.uint8)
    pick = builtin_registry().create(
        "inspect.select_pick",
        parameters={
            "footprint": [-4, -4, 8, 8],
            "angle_tolerance": 10,
        },
    )
    inputs = {"image": image, "matches": [match(28, 30, angle=90), match(70, 60)]}
    result = pick.execute(inputs)
    objects = result.drawings["pick clearance"].objects
    assert [obj.kind for obj in objects] == ["polyline", "polyline", "marker", "text"]
    assert objects[-1].text == "PICK"
    assert objects[-2].points == ((70.0, 60.0),)
    assert np.any(result.outputs["overlay"])
    assert not np.any(image)

    pick.set_graphics_mode("off")
    without_drawing = pick.execute(inputs)
    assert not without_drawing.drawings
    assert not without_drawing.graphics
    np.testing.assert_array_equal(result.outputs["overlay"], without_drawing.outputs["overlay"])

    pick.parameters["draw_overlay"] = False
    result = pick.execute(inputs)
    assert result.outputs["overlay"] is NO_VALUE
    assert result.outputs["pose"]["origin"] == [70, 60]


def test_pick_checks_mask_inside_the_footprint_independently_of_the_ring():
    image = np.zeros((96, 128), np.uint8)
    mask = np.zeros_like(image)
    mask[68, 89] = 255
    block = builtin_registry().create("inspect.select_pick", parameters={
        "footprint": [-5, -5, 10, 10], "clearance": 4, "require_occlusion_mask": True,
    })
    inputs = {
        "image": image, "matches": [match(25, 35), match(89, 68)],
        "occupancy": mask, "occlusion": mask,
    }
    result = block.execute(inputs)
    assert result is not None, block.error
    assert result.outputs["pose"]["origin"] == [25, 35]
    row = result.outputs["candidates"][1]
    assert row["occupied_pixels"] == 0
    assert row["occluded_pixels"] == 1 and row["footprint_pixels"] == 121
    assert row["reasons"] == ["footprint_occluded"]
    assert any(
        "occluded" in obj.text for obj in result.drawings["pick clearance"].objects
    )

    block.parameters["maximum_occluded_fraction"] = 1 / row["footprint_pixels"]
    accepted = block.execute(inputs)
    assert accepted.outputs["pose"]["origin"] == [89, 68]


def test_pick_occlusion_rejects_stale_masks_and_missing_required_evidence():
    image = np.zeros((96, 128), np.uint8)
    clock = TicketClock()
    ticket = clock.issue("pick")
    spatial = frame([128, 96], "pick")
    source = ValuePacket(image, {"spatial": spatial, "ticket": ticket})
    block = builtin_registry().create(
        "inspect.select_pick", parameters={"require_occlusion_mask": True},
    )
    inputs = {"image": source, "matches": [match(65, 48)]}
    assert block.execute(inputs) is None
    assert "requires an occlusion mask" in block.error
    for payload, expected in (
        ({"spatial": spatial, "ticket": clock.issue("pick")}, "current pick ticket"),
        ({"spatial": frame([128, 96], "other"), "ticket": ticket}, "pick image frame"),
    ):
        blocked = block.execute({**inputs, "occlusion": ValuePacket(image, payload)})
        assert blocked is None and expected in block.error


def test_ring_evidence_is_independent_of_occupancy_and_footprint():
    image = np.zeros((96, 128), np.uint8)
    observed = np.full_like(image, 255)
    observed[68, [89, 95]] = 0
    block = builtin_registry().create("inspect.select_pick", parameters={
        "footprint": [-5, -5, 10, 10], "clearance": 4, "minimum_observed_ring_fraction": 1,
    })
    inputs = {"image": image, "matches": [match(25, 35), match(89, 68)], "occupancy": image}
    result = block.execute({**inputs, "observed": observed})
    assert result is not None and result.passed, block.error
    assert result.outputs["pose"]["origin"] == [25, 35]
    downstream = result.outputs["candidates"][1]
    assert downstream["occupied_pixels"] == 0
    assert downstream["ring_pixels"] == 240 and downstream["observed_ring_pixels"] == 239
    assert downstream["reasons"] == ["clearance_observation_below_minimum"]

    block.parameters["minimum_observed_ring_fraction"] = 239 / 240
    inclusive = block.execute({**inputs, "observed": observed})
    assert inclusive.outputs["pose"]["origin"] == [89, 68]

    missing = block.execute(inputs)
    assert not missing.passed and missing.outputs["pose"] is NO_VALUE
    assert {r["code"] for r in missing.fail_reasons} == {
        "no_pick_candidate", "clearance_observation_unavailable",
    }

    block.parameters["clearance"] = 0
    empty_ring = block.execute({**inputs, "observed": observed})
    assert not empty_ring.passed
    assert empty_ring.outputs["candidates"][1]["ring_pixels"] == 0


def test_observation_mask_checks_capture_ticket():
    image = np.zeros((96, 128), np.uint8)
    clock = TicketClock()
    spatial = frame([128, 96], "pick")
    source = ValuePacket(image, {"spatial": spatial, "ticket": clock.issue("view")})
    stale = ValuePacket(image, {"spatial": spatial, "ticket": clock.issue("view")})
    block = builtin_registry().create("inspect.select_pick")
    assert block.execute({"image": source, "matches": [match(25, 35)], "observed": stale}) is None
    assert "Observed mask needs the current pick ticket" in block.error


@pytest.mark.local_examples
def test_conveyor_ring_evidence_replays_after_relocation_and_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/applications/conveyor_pick"
    copied = tmp_path / "conveyor"
    shutil.copytree(root, copied)
    saved = tmp_path / "conveyor ring review.json"
    with ProjectSession.open(copied / "ring_observation.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        controls = (
            ([363, 286], []),
            ([138, 130], ["clearance_observation_below_minimum"]),
            (None, ["clearance_observation_below_minimum"]),
            ([138, 130], ["occupancy_in_clearance"]),
        )
        for index, (origin, reasons) in enumerate(controls):
            graph.run()
            pick = graph.blocks["conveyor_pick"].last_result
            pose = pick.outputs["pose"]
            assert (None if pose is NO_VALUE else pose["origin"]) == origin
            candidates = pick.outputs["candidates"]
            assert len(candidates) == 2
            downstream = max(candidates, key=lambda row: row["downstream_position"])
            assert downstream["reasons"] == reasons
            if index in (1, 2):
                assert downstream["occupied_pixels"] == 0
                assert downstream["observed_ring_fraction"] < 0.97
            else:
                assert downstream["observed_ring_fraction"] == 1
            final = graph.blocks["judge"].last_result
            assert final.passed is (origin is not None)
            if origin is None:
                codes = {r["code"] for r in final.fail_reasons}
                assert "clearance_observation_below_minimum" in codes
        strip = graph.filmstrip.snapshot()
        assert [row["state"] for row in strip] == ["pass", "pass", "fail", "pass"]
        assert all(row["thumbnail"] for row in strip)


@pytest.mark.local_examples
def test_conveyor_occlusion_replay_keeps_precise_rejections_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/applications/conveyor_pick"
    saved = tmp_path / "conveyor occlusion.json"
    with ProjectSession.open(root / "occlusion_review.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        expected = ([363, 286], [138, 130], None, [138, 130])
        for i, origin in enumerate(expected):
            graph.run()
            block = graph.blocks["conveyor_pick"]
            result = block.last_result
            assert result is not None, block.error
            assert len(result.outputs["candidates"]) == 2
            pose = result.outputs["pose"]
            found = None if pose is NO_VALUE else pose["origin"]
            assert found == origin
            downstream = max(
                result.outputs["candidates"], key=lambda item: item["downstream_position"],
            )
            if i in (1, 2):
                assert downstream["occluded_pixels"] == 168
                assert downstream["occupied_pixels"] == 0
                assert downstream["reasons"] == ["footprint_occluded"]
            if i == 3:
                assert downstream["reasons"] == ["occupancy_in_clearance"]
                assert downstream["occluded_pixels"] == 0
            final = graph.blocks["judge"].last_result
            assert final.passed is (origin is not None)
            if origin is None:
                assert "footprint_occluded" in {reason["code"] for reason in final.fail_reasons}
            assert graph.blocks["review"].last_result is not None
        assert [row["state"] for row in graph.filmstrip.snapshot()] == [
            "pass", "pass", "fail", "pass",
        ]
