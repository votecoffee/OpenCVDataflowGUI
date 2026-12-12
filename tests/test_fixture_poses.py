"""Check the geometry and packet contract of the reusable fixture checker."""

import numpy as np
import pytest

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
