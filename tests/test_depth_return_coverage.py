"""Regression checks for missing depth in inspection regions."""

import numpy as np
import pytest

from opencv_dataflow.depth_return_coverage import CheckDepthCoverage
from opencv_dataflow.images import DepthArray
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock


def _codes(result):
    return {reason["code"] for reason in result.fail_reasons}


@pytest.mark.parametrize(("connectivity", "size", "bounds"), [
    ("4", 1, [0, 0, 1, 1]),
    ("8", 2, [0, 0, 2, 2]),
])
def test_diagonal_gaps_and_inclusive_limits(connectivity, size, bounds):
    depth = np.array([[0, 15], [15, 65535]], np.uint16)
    block = CheckDepthCoverage(parameters={
        "minimum_coverage": 0.5,
        "maximum_missing_component_pixels": 1,
        "connectivity": connectivity,
    })
    result = block.execute({"depth": depth})
    assert result.passed is (connectivity == "4")
    assert _codes(result) == (set() if result.passed else {"depth_return_contiguous_gap"})
    report = result.outputs["report"]
    assert report["coverage"] == 0.5
    assert report["largest_missing_component_pixels"] == size
    assert report["largest_missing_component_bounds"] == bounds
    np.testing.assert_array_equal(result.outputs["depth"], depth)
    np.testing.assert_array_equal(result.outputs["missing_mask"], [[255, 0], [0, 255]])
    np.testing.assert_array_equal(result.outputs["valid_mask"], [[0, 255], [255, 0]])


def test_mask_and_region_measured_on_depth_grid():
    depth = DepthArray([[1, 2, 3], [np.nan, np.inf, 4], [-5, 6, 7]], "mm")
    block = CheckDepthCoverage(parameters={"minimum_coverage": 0.7})
    mask = np.full((3, 3), 255, np.uint8)
    mask[0, 1] = 0
    result = block.execute({
        "depth": depth, "mask": mask,
        "region": {
            "model": "image_region_v1", "image_size": [3, 3],
            "shape": "rectangle", "rectangle": [0, 0, 2, 3],
        },
    })
    assert _codes(result) == {"depth_return_coverage"}
    report = result.outputs["report"]
    assert report["selected_pixels"] == 5
    assert report["valid_pixels"] == 2
    assert report["missing_pixels"] == 3
    assert report["largest_missing_component_bounds"] == [0, 1, 2, 2]
    assert result.outputs["depth"].units == "mm"
    np.testing.assert_array_equal(result.outputs["depth"], depth)
    np.testing.assert_array_equal(
        result.outputs["missing_mask"], [[0, 0, 0], [255, 255, 0], [255, 0, 0]],
    )


def test_empty_selection_and_no_returns_fail_even_with_zero_limit():
    block = CheckDepthCoverage(parameters={"minimum_coverage": 0})
    depth = np.zeros((2, 2), np.float32)
    mask = np.zeros_like(depth, dtype=np.uint8)
    result = block.execute({"depth": depth, "mask": mask})
    assert _codes(result) == {"depth_return_empty_selection"}
    assert result.outputs["report"]["coverage"] is None
    assert result.outputs["report"]["largest_missing_component_bounds"] is None
    result = block.execute({"depth": depth})
    assert _codes(result) == {"depth_return_coverage"}
    assert result.outputs["report"]["coverage"] == 0
    assert result.outputs["report"]["largest_missing_component_pixels"] == 4


@pytest.mark.parametrize("different", ["ticket", "frame"])
def test_reject_stale_or_misaligned_mask(different):
    block = CheckDepthCoverage()
    depth = np.ones((2, 2), np.float32)
    mask = np.ones((2, 2), np.uint8)
    clock = TicketClock()
    ticket = clock.issue("source")
    mask_ticket = clock.issue("source") if different == "ticket" else ticket
    frame_id = "other" if different == "frame" else "camera"
    result = block.execute({
        "depth": ValuePacket(depth, {"ticket": ticket, "spatial": frame([2, 2], "camera")}),
        "mask": ValuePacket(mask, {"ticket": mask_ticket, "spatial": frame([2, 2], frame_id)}),
    })
    assert result is None and block.state == "error"
    assert different in block.error


@pytest.mark.parametrize("typed", [False, True])
def test_work_range_counts_present_but_unusable_samples_separately(typed):
    if typed:
        depth = DepthArray([[99.9, 100, 200], [200.1, np.nan, -1]], "mm")
    else:
        depth = np.array([[999, 1000, 2000], [2001, 65535, 0]], np.uint16)
    block = CheckDepthCoverage(parameters={
        "check_work_range": True,
        "minimum_depth_m": 0.1,
        "maximum_depth_m": 0.2,
        "input_units": "m" if typed else "mm",
        "units_per_sample": 0.1,
        "minimum_coverage": 1 / 3,
        "maximum_out_of_range_component_pixels": 2,
    })
    result = block.execute({"depth": depth})
    assert result is not None and result.passed, block.error
    report = result.outputs["report"]
    assert report["selected_pixels"] == 6
    assert report["valid_pixels"] == report["missing_pixels"] == 2
    np.testing.assert_array_equal(result.outputs["depth"], depth)
    np.testing.assert_array_equal(result.outputs["valid_mask"], [[0, 255, 255], [0, 0, 0]])
    np.testing.assert_array_equal(result.outputs["missing_mask"], [[0, 0, 0], [0, 255, 255]])
    np.testing.assert_array_equal(result.outputs["out_of_range_mask"], [[255, 0, 0], [255, 0, 0]])
    limits = report["work_range"]
    assert limits["available_pixels"] == 4
    assert limits["too_near_pixels"] == limits["too_far_pixels"] == 1
    assert limits["largest_out_of_range_component_bounds"] == [0, 0, 1, 2]

    block.parameters["maximum_out_of_range_component_pixels"] = 1
    result = block.execute({"depth": depth})
    assert result is not None and not result.passed
    assert _codes(result) == {"depth_return_contiguous_out_of_range"}
    assert "Largest out-of-range depth patch" in result.drawings

    block.parameters["check_work_range"] = False
    result = block.execute({"depth": depth})
    assert result is not None and result.passed
    assert "work_range" not in result.outputs["report"]
    assert result.outputs["report"]["valid_pixels"] == 4


def test_work_range_rejects_reversed_distances():
    block = CheckDepthCoverage(parameters={
        "check_work_range": True, "minimum_depth_m": 2.0, "maximum_depth_m": 1.0,
    })
    assert block.execute({"depth": np.ones((2, 2), np.float32)}) is None
    assert "Minimum depth" in block.error
