"""Verify image-aligned appearance costs and scope bounds on contour pairs."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.shape_context import sample_closed_contour
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

ROOT = Path(__file__).resolve().parents[1] / "examples/opencv tools/shape_context_appearance"
TYPE = "inspect.shape_context_appearance"
POINTS = np.array([[21, 28], [76, 23], [93, 45], [82, 76], [34, 68]], np.float64)


@pytest.fixture(scope="module")
def registry():
    return builtin_registry()


def inputs(reference, sample, left=POINTS, right=POINTS):
    return {
        "reference": left.tolist(),
        "sample": right.tolist(),
        "reference_image": reference,
        "sample_image": sample,
    }


def test_brightness_differences_are_symmetric_and_byte_mode_matches_opencv(registry):
    reference = np.full((100, 120), 128, np.uint8)
    bright, dark = (np.full_like(reference, value) for value in (171, 85))
    block = registry.create(
        TYPE, parameters={"samples": 48, "shape_weight": 0.0, "bending_weight": 0.0}
    )
    results = [block.execute(inputs(reference, image)) for image in (bright, dark)]
    assert all(result and result.passed for result in results), block.error
    assert all(
        result.outputs["appearance_distance"] == pytest.approx((43 / 255) ** 2, abs=4e-8)
        for result in results
    )

    byte = registry.create(
        TYPE, parameters={"samples": 48, "appearance_metric": "OpenCV byte cost"}
    )
    cost = cv2.createChiHistogramCostExtractor(12, 0.2)
    tf = cv2.createThinPlateSplineShapeTransformer()
    native = cv2.createShapeContextDistanceExtractor(12, 4, 0.2, 2.0, 1, cost, tf)
    native.setShapeContextWeight(0.0)
    native.setBendingEnergyWeight(0.0)
    native.setImageAppearanceWeight(1.0)
    native.setStdDev(8.0)
    contour = sample_closed_contour(POINTS, 48, preserve_coordinates=True)
    for image in (bright, dark):
        native.setImages(reference, image)
        expected = native.computeDistance(contour, contour)
        result = byte.execute(inputs(reference, image))
        assert result and result.passed, byte.error
        assert result.outputs["appearance_distance"] == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("alignment", ("thin-plate spline", "full affine", "partial affine"))
def test_exact_translation_restores_appearance_in_either_alignment_direction(registry, alignment):
    shape = (110, 130)
    reference = np.full(shape, 30, np.uint8)
    cv2.fillPoly(reference, [POINTS.astype(np.int32)], 185)
    cv2.line(reference, (32, 40), (62, 44), 70, 4)
    dx, dy = 11, -6
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    sample = cv2.warpAffine(reference, transform, shape[::-1], borderValue=30)
    block = registry.create(TYPE, parameters={"samples": 48, "alignment": alignment})
    result = block.execute(inputs(reference, sample, POINTS, POINTS + [dx, dy]))
    assert result and result.passed, block.error
    assert result.outputs["appearance_distance"] < 2e-7
    assert result.outputs["report"]["coverage"] > 0.98


def test_frame_ticket_and_coordinate_alignment_guard(registry):
    reference = np.full((100, 120), 128, np.uint8)
    block = registry.create(TYPE)
    grid = frame([120, 100], "one")
    camera = frame([120, 100], "two")
    clock = TicketClock("appearance")
    image_ticket = clock.issue("image")
    data = inputs(reference, reference)
    data["sample_image"] = ValuePacket(reference, {"spatial": grid, "ticket": image_ticket})
    data["sample"] = ValuePacket(POINTS.tolist(), {"spatial": camera})
    assert block.execute(data) is None
    assert "different image frame" in block.error
    data["sample"] = ValuePacket(POINTS.tolist(), {"spatial": grid, "ticket": clock.issue("other")})
    assert block.execute(data) is None
    assert "different tickets" in block.error
    data["sample"] = (POINTS + [100, 0]).tolist()
    assert block.execute(data) is None
    assert "inside its image" in block.error


def test_coverage_gate_and_native_iteration_constraint(registry):
    image = np.full((100, 120), 128, np.uint8)
    edge = [[2, 2], [50, 2], [50, 44], [2, 44]]
    block = registry.create(TYPE, parameters={"minimum_coverage": 0.99, "appearance_sigma": 12.0})
    result = block.execute(inputs(image, image, np.asarray(edge), np.asarray(edge)))
    assert result and not result.passed, block.error
    assert result.outputs["report"]["coverage"] < 0.99
    assert result.fail_reasons[0]["code"] == "shape_appearance.insufficient_support"
    block.parameters["iterations"] = 2
    assert block.execute(inputs(image, image)) is None
    assert "one alignment round" in block.error


@pytest.mark.parametrize("profile", ("debug", "lean"))
def test_saved_cases_rank_markings_after_identical_deformation(registry, profile):
    measured = []
    for case, expected, distance in (
        ("correct", True, 0.05592079),
        ("lookalike", False, 0.10046782),
    ):
        graph = Graph.load(ROOT / f"{case}_markings.json", registry)
        try:
            graph.set_run_profile(profile)
            graph.set_branch_workers(3)
            graph.run()
            block = graph.blocks["compare"]
            result = block.last_result
            assert result and result.passed is expected, block.error
            assert graph.blocks["judgment"].last_result.final_judgment is expected
            assert block_entry(block).path[:2] == ("OpenCV", "Shape Distance and Matching (shape)")
            assert bool(result.drawings) == (profile == "debug")
            assert result.outputs["distance"] == pytest.approx(distance, abs=2e-6)
            assert result.outputs["report"]["coverage"] > 0.99
            measured.append(result.outputs)
        finally:
            graph.close()
    assert measured[0]["geometry_distance"] == measured[1]["geometry_distance"]
    assert measured[0]["appearance_distance"] < 0.35 * measured[1]["appearance_distance"]
