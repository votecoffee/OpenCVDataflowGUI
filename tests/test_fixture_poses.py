"""Check the geometry and packet contract of the reusable fixture checker."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.fixture_poses import VerifyFixturePoses
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.payloads import frame, image_with_payload
from opencv_dataflow.poses import local_offset, make_pose
from opencv_dataflow.tickets import TicketClock

SLOTS = [
    {"id": "left", "bounds": [0, 0, 40, 50]},
    {"id": "right", "bounds": [40, 0, 40, 50], "required": False},
]


def pose(x, y, angle, payload=None):
    return make_pose(local_offset(x, y, angle), [100, 60], payload or {})


def test_wraps_at_part_symmetry_and_assigns_touching_slot_edges():
    block = VerifyFixturePoses(
        parameters={"slots": SLOTS, "angle_period": "180", "angle_tolerance": 5.0}
    )
    image = np.full((60, 100, 3), 30, np.uint8)
    result = block.execute({"image": image, "matches": [pose(15, 10, -175), pose(40, 20, 5)]})
    assert result.passed
    np.testing.assert_array_equal(result.outputs["image"], image)
    rows = result.outputs["report"]["slots"]
    assert [row["status"] for row in rows] == ["pass", "pass"]
    assert [row["angle_error"] for row in rows] == pytest.approx([5, 5])
    assert result.drawings["Fixture poses"].objects
    assert np.any(result.graphics["Fixture poses"] != image)


def test_reports_duplicate_optional_empty_and_outside_matches():
    block = VerifyFixturePoses(parameters={"slots": SLOTS})
    image = np.zeros((60, 100), np.uint8)
    result = block.execute(
        {
            "image": image,
            "matches": {
                "model": "pattern_matches_v1",
                "items": [{"pose": pose(x, 20, 0)} for x in (15, 18, 90)],
            },
        }
    )
    assert not result.passed
    report = result.outputs["report"]
    assert [row["status"] for row in report["slots"]] == ["duplicate", "empty"]
    assert report["unexpected"][0]["origin"] == [90, 20]
    assert [reason["code"] for reason in result.fail_reasons] == [
        "fixture.multiple_parts",
        "fixture.unexpected_part",
    ]


def test_reprojects_shared_grid_and_rejects_unrelated_root():
    target = frame([100, 60], "fixture")
    local = {**target, "to_root": [[1, 0, 30], [0, 1, 0], [0, 0, 1]]}
    image = image_with_payload(np.zeros((60, 100), np.uint8), {"spatial": target})
    block = VerifyFixturePoses(parameters={"slots": SLOTS})
    block.input_payloads = {"image": {}, "matches": {}}
    result = block.process({"image": image, "matches": [pose(5, 20, 0, {"spatial": local})]})
    assert result.outputs["report"]["slots"][0]["detections"][0]["origin"] == [35, 20]
    with pytest.raises(ValueError, match="different coordinate roots"):
        unrelated = pose(5, 20, 0, {"spatial": frame([100, 60], "unrelated")})
        block.process({"image": image, "matches": [unrelated]})


def test_validates_slots_and_rejects_stale_ticket():
    with pytest.raises(ValidationError, match="must not overlap"):
        slots = [*SLOTS, {"id": "overlap", "bounds": [39, 0, 40, 50]}]
        VerifyFixturePoses(parameters={"slots": slots}).validate_parameters()
    with pytest.raises(ValidationError, match="half the period"):
        VerifyFixturePoses(
            parameters={"slots": SLOTS, "angle_period": "90", "angle_tolerance": 46}
        ).validate_parameters()

    block = VerifyFixturePoses(parameters={"slots": SLOTS})
    image = np.zeros((60, 100), np.uint8)
    clock = TicketClock()
    block.input_payloads = {"image": {"ticket": clock.issue("fixture")}, "matches": {}}
    stale = pose(5, 20, 0, {"ticket": clock.issue("fixture")})
    with pytest.raises(ValidationError, match="current image ticket"):
        block.process({"image": image, "matches": [stale]})


def test_reports_empty_matches_with_graphics_disabled():
    block = VerifyFixturePoses(parameters={"slots": SLOTS})
    block.set_graphics_mode("off")
    result = block.execute({"image": np.zeros((60, 100), np.uint8), "matches": []})
    assert not result.passed
    assert [row["status"] for row in result.outputs["report"]["slots"]] == ["missing", "empty"]
    assert [reason["code"] for reason in result.fail_reasons] == ["fixture.missing_part"]
    assert not result.drawings
    assert not result.graphics


def test_fixture_footprint_uses_full_pose_and_inclusive_clearance():
    image = np.zeros((60, 100), np.uint8)
    checker = VerifyFixturePoses(parameters={
        "slots": SLOTS, "footprint": [-10, -5, 20, 10], "minimum_clearance": 1,
        "angle_period": "90", "angle_tolerance": 5,
    })
    straight = checker.execute({"image": image, "matches": [pose(28, 25, 0)]})
    assert straight.passed
    slot = straight.outputs["report"]["slots"][0]
    assert slot["footprint_clearance"] == pytest.approx(1)
    assert slot["footprint_limiting_edge"] == "right"
    assert slot["footprint_passed"]

    checker.parameters["minimum_clearance"] = 6
    near = checker.execute({"image": image, "matches": [pose(28, 25, 0)]})
    assert near.outputs["report"]["slots"][0]["status"] == "footprint"
    assert [reason["code"] for reason in near.fail_reasons] == ["fixture.footprint_clearance"]

    rotated = checker.execute({"image": image, "matches": [pose(28, 25, 90)]})
    assert rotated.passed
    assert rotated.outputs["report"]["slots"][0]["footprint_clearance"] == pytest.approx(6)
    assert any(obj.closed for obj in rotated.drawings["Fixture poses"].objects)

    scaled = make_pose(local_offset(28, 25, 90) @ np.diag([2, 2, 1]), [100, 60], {})
    result = checker.execute({"image": image, "matches": [scaled]})
    assert not result.passed
    assert result.outputs["report"]["slots"][0]["footprint_clearance"] == pytest.approx(1)

    failed = checker.execute({"image": image, "matches": [pose(28, 25, 30)]})
    row = failed.outputs["report"]["slots"][0]
    assert row["status"] == "angle"
    assert row["footprint_clearance"] < 0
    assert [reason["code"] for reason in failed.fail_reasons] == [
        "fixture.angle_out_of_range", "fixture.footprint_clearance",
    ]


def test_fixture_position_is_inclusive_and_independent_of_angle_and_clearance():
    slots = [{**SLOTS[0], "expected_origin": [20, 25]}, SLOTS[1]]
    block = VerifyFixturePoses(parameters={
        "slots": slots, "position_tolerance": 5, "angle_tolerance": 5,
        "footprint": [-10, -5, 20, 10], "minimum_clearance": 6,
    })
    image = np.zeros((60, 100, 3), np.uint8)
    boundary = block.execute({"image": image, "matches": [pose(23, 21, 0), pose(60, 25, 0)]})
    assert boundary is not None and boundary.passed, block.error
    checked, unchanged = boundary.outputs["report"]["slots"]
    assert checked["position_offset"] == [3, -4]
    assert checked["position_error"] == pytest.approx(5)
    assert checked["position_passed"] is True
    assert "position_passed" not in unchanged

    failed = block.execute({"image": image, "matches": [pose(20, 18, 0)]})
    checked = failed.outputs["report"]["slots"][0]
    assert checked["status"] == "position" and checked["footprint_passed"]
    assert [r["code"] for r in failed.fail_reasons] == ["fixture.position_out_of_range"]
    markers = [o for o in failed.drawings["Fixture poses"].objects if o.kind == "marker"]
    assert [o.points for o in markers] == [((20, 25),)]

    failed = block.execute({"image": image, "matches": [pose(33, 25, 10)]})
    assert {r["code"] for r in failed.fail_reasons} == {
        "fixture.angle_out_of_range", "fixture.footprint_clearance",
        "fixture.position_out_of_range",
    }

    slots[0]["expected_origin"] = [40, 25]
    with pytest.raises(ValidationError, match="origin .* inside"):
        block.validate_parameters({**block.parameters, "slots": slots})


@pytest.mark.local_examples
def test_tray_seating_replays_after_relocation_and_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/applications/tray_orientation"
    relocated = tmp_path / "tray"
    shutil.copytree(root, relocated)
    saved = tmp_path / "tray seating review.json"
    with ProjectSession.open(relocated / "seating.json") as session:
        session.save(saved)

    controls = (
        ("01_pass", True, 0, set()),
        ("11_position_within", True, 3.61, set()),
        ("12_position_shifted", False, 9, {"fixture.position_out_of_range"}),
        ("05_near_rim", False, 18,
         {"fixture.position_out_of_range", "fixture.footprint_clearance"}),
    )
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        for name, passed, error, reasons in controls:
            graph.run()
            tool = graph.blocks["tray_check"]
            result = tool.last_result
            assert result is not None, tool.error
            report = result.outputs["report"]
            assert report["position_tolerance"] == 5.0
            a1 = report["slots"][0]
            assert a1["position_error"] == pytest.approx(error, abs=1.2)
            assert a1["position_passed"] is passed
            assert a1["footprint_passed"] is (name != "05_near_rim")
            assert abs(a1["angle_error"]) <= 8
            final = graph.blocks["judge"].last_result
            assert final.passed is passed
            expected_reasons = reasons | ({"core.toolblock.failed"} if reasons else set())
            assert {r["code"] for r in final.fail_reasons} == expected_reasons
            assert result.payloads["report"]["ticket"]["value"] == f"{name}.png"
            assert "skipped 0" in graph.blocks["overlay"].last_result.message
        assert [(row["filename"], row["state"]) for row in graph.filmstrip.snapshot()] == [
            (f"{name}.png", "pass" if passed else "fail") for name, passed, _, _ in controls
        ]


@pytest.mark.local_examples
def test_saved_tray_footprint_replay_remains_ticketed_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/applications/tray_orientation"
    copy = tmp_path / "footprint review.json"
    with ProjectSession.open(root / "footprint_clearance.json") as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        controls = (
            ("01_pass", True, None, 18.17),
            ("05_near_rim", False, "fixture.footprint_clearance", 1.99),
            ("06_overhang", False, "fixture.footprint_clearance", -14.01),
            ("02_wrong_angle", False, "fixture.angle_out_of_range", 18.17),
        )
        for name, passed, reason, clearance in controls:
            graph.run()
            block = graph.blocks["tray_check"]
            result = block.last_result
            assert result is not None, block.error
            assert result.payloads["report"]["ticket"]["value"] == f"{name}.png"
            a1 = result.outputs["report"]["slots"][0]
            assert a1["footprint_clearance"] == pytest.approx(clearance, abs=0.3)
            x, y = a1["detections"][0]["origin"]
            assert 73 <= x < 188 and 50 <= y < 165
            assert abs(a1["angle_error"]) <= 8
            final = graph.blocks["judge"].last_result
            assert final.passed is passed
            if reason:
                assert reason in {item["code"] for item in final.fail_reasons}
            assert graph.blocks["review"].last_result is not None
        assert [(item["filename"], item["state"]) for item in graph.filmstrip.snapshot()] == [
            (f"{name}.png", "pass" if passed else "fail") for name, passed, _, _ in controls
        ]


@pytest.mark.local_examples
def test_registered_tray_runs_only_with_the_taught_marker_set_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/applications/tray_orientation"
    saved = tmp_path / "registered tray.json"
    with ProjectSession.open(root / "fiducial_registration.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        outcomes = (
            ("07_marked_tray.png", True, None),
            ("08_moved_tray.png", True, None),
            ("09_moved_wrong_angle.png", False, "fixture.angle_out_of_range"),
            ("10_wrong_marker_id.png", False, "aruco_missing_ids"),
        )
        for filename, expected, reason in outcomes:
            graph.run()
            ticket = graph.blocks["replay"].last_result.outputs["ticket"]
            assert ticket["value"] == filename
            events = graph.ticket_results.find(ticket)["events"]
            final, = (event for event in events if event["final_judgment"] is not None)
            assert final["final_judgment"] is expected
            if reason:
                assert reason in {entry["code"] for entry in final["fail_reasons"]}
            marker_hold = reason == "aruco_missing_ids"
            assert final["source"]["path"] == ("hold" if marker_hold else "judge")
            ran = {event["source"]["path"] for event in events}
            assert ("rectify" in ran) is not marker_hold
            assert ("tray_check" in ran) is not marker_hold
            markers = graph.blocks["markers"].last_result.outputs["report"]
            assert markers["detection_count"] == 4
            assert markers["point_ids"] == ([] if marker_hold else [17, 4, 23, 8])
            assert markers["missing_ids"] == ([23] if marker_hold else [])
            overlay = graph.blocks["overlay"].last_result
            assert overlay.outputs["image"].shape[:2] == (580, 690)
            assert f"Overlaid {1 if marker_hold else 3} layers" in overlay.message
            assert "skipped 0" in overlay.message
            if not marker_hold:
                report = graph.blocks["tray_check"].last_result.outputs["report"]
                b1 = report["slots"][2]
                assert b1["id"] == "B1"
                assert b1["angle_error"] == pytest.approx(5 if expected else 30, abs=1)
                assert b1["footprint_clearance"] >= 6
        assert [(row["filename"], row["state"]) for row in graph.filmstrip.snapshot()] == [
            (name, "pass" if expected else "fail") for name, expected, _ in outcomes
        ]
