"""Verify native gap boundaries, seeded search and line collection geometry."""

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

transform = pytest.importorskip("skimage.transform")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/probabilistic_hough_line/probabilistic_hough_line.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.probabilistic_hough_line", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_example_joins_exactly_six_missing_pixels_and_propagates_source_context(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["edges"].last_result
        for key, expected_ranges, lengths in (
            ("separate", [(58, 112), (18, 51)], [54, 33]),
            ("joined", [(18, 112)], [94]),
        ):
            result = graph.blocks[key].last_result
            segments = result.outputs["segments"]
            assert all(segment[1] == segment[3] == 39 for segment in segments)
            assert [tuple(sorted((x0, x1))) for x0, _, x1, _ in segments] == expected_ranges
            assert result.outputs["report"]["edge_pixel_count"] == 89
            assert result.outputs["report"]["seed"] == 0
            items = result.outputs["collection"]["items"]
            assert [item["metrics"]["length"] for item in items] == lengths
            for field in ("spatial", "ticket"):
                assert result.payloads["collection"][field] == source.payloads["image"][field]
            assert bool(result.drawings) == (profile == "debug")
    finally:
        graph.close()


def test_seed_and_restricted_angle_sweep_match_the_native_calls():
    edge = np.zeros((71, 93), np.uint8)
    for start, end in (
        ((4, 12), (83, 12)),
        ((52, 4), (52, 65)),
        ((6, 59), (72, 15)),
        ((19, 46), (83, 46)),
    ):
        cv2.line(edge, start, end, 255, 1)
    random = np.random.default_rng(21)
    edge[random.integers(0, 71, 80), random.integers(0, 93, 80)] = 255
    mask = np.full_like(edge, 255)
    mask[:, 74:] = 0
    block = _block(
        threshold=7,
        line_length=20,
        line_gap=2,
        angle_bins=88,
        theta_start_degrees=-88,
        theta_span_degrees=176,
        maximum_lines=3,
    )
    inputs = {"image": edge, "mask": mask}
    theta = np.deg2rad(np.arange(-88, 88, 2))
    outputs = []
    for seed in (3, 7, 3):
        block.parameters["seed"] = seed
        result = block.execute(inputs)
        assert result and result.passed, block.error
        expected = transform.probabilistic_hough_line(
            np.where(mask, edge, 0),
            threshold=7,
            line_length=20,
            line_gap=2,
            theta=theta,
            rng=seed,
        )
        assert result.outputs["report"]["native_line_count"] == len(expected) > 3
        expected = sorted(expected, key=lambda line: -math.dist(*line))[:3]
        outputs.append(result.outputs["segments"])
        assert outputs[-1] == [[*a, *b] for a, b in expected]
    assert outputs[0] == outputs[2]
    assert outputs[0] != outputs[1]


def test_native_projected_length_and_work_guards():
    edge = np.zeros((30, 40), np.uint8)
    cv2.line(edge, (5, 8), (15, 18), 255, 1)
    block = _block(threshold=3, line_length=11, angle_bins=1, theta_start_degrees=-45, line_gap=0)
    result = block.execute({"image": edge})
    assert result is not None and not result.passed
    assert result.outputs["segments"] == []
    block.parameters["line_length"] = 10
    result = block.execute({"image": edge})
    assert result.passed and result.outputs["count"] == 1
    assert result.outputs["collection"]["items"][0]["metrics"]["length"] == pytest.approx(
        10 * np.sqrt(2)
    )

    tall = np.zeros((1024, 1024), np.uint8)
    tall[:64] = 255
    assert block.execute({"image": tall}) is None
    assert "trace work limit" in block.error
