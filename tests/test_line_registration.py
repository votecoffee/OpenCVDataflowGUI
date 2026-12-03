"""Verify supporting-line fits on annotated fragments and native LBD matches."""

import json
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

EXAMPLE = Path(__file__).parents[1] / "examples/opencv tools/line_registration"
TYPE = "inspect.register_line_matches"
AFFINE = np.array([[1.09, 0.15, 45.0], [-0.08, 0.91, 34.0]])
SIZE = [480, 320]
TARGET = [600, 390]


def apply(points, matrix=AFFINE):
    return np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]


def match_record(source, target):
    return {
        "query_size": SIZE,
        "train_size": TARGET,
        "query_segments": np.asarray(source).tolist(),
        "train_segments": np.asarray(target).tolist(),
        "query_context": {"spatial": frame(SIZE, "source")},
        "train_context": {"spatial": frame(TARGET, "reference")},
    }


def test_partial_reversed_rectangle_and_false_pairs_recover_full_affine():
    # The two views see disjoint fragments of each rectangle side.
    vertices = np.array([[55, 60], [335, 60], [335, 241], [55, 241]])
    directions = np.roll(vertices, -1, axis=0) - vertices
    visible = vertices[:, None] + directions[:, None] * np.array([0.05, 0.42])[None, :, None]
    other = vertices[:, None] + directions[:, None] * np.array([0.92, 0.62])[None, :, None]
    false_source = np.array([[[20, 80], [42, 157]], [[98, 26], [251, 53]], [[60, 113], [89, 135]]])
    false_target = np.array(
        [[[240, 180], [261, 230]], [[45, 105], [330, 150]], [[330, 50], [471, 8]]]
    )
    order = [4, 0, 5, 1, 2, 6, 3]
    source = np.concatenate((visible, false_source))[order]
    target = np.concatenate((apply(other), false_target))[order]
    record = match_record(source, target)
    ticket = TicketClock("lines").issue("camera", "fixed", "panel")
    tool = builtin_registry().create(
        TYPE,
        parameters={
            "min_inlier_ratio": 0.55,
            "ransac_pixels": 0.2,
        },
    )
    result = tool.execute({"matches": ValuePacket(record, {"ticket": ticket})})
    assert result and result.passed, tool.error
    assert result.outputs["inliers"] == 4
    fit = result.outputs["fit"]
    assert fit["inlier_mask"] == [False, True, False, True, True, False, True]
    assert fit["rms_pixels"] < 1e-7
    assert fit["source_context"] == record["query_context"]["spatial"]
    assert fit["target_context"] == record["train_context"]["spatial"]
    assert result.payloads["transform"]["ticket"] == ticket
    transform = result.outputs["transform"]
    assert transform["model"] == "image_affine_v1"
    held_out = [[35, 190], [136, 164], [358, 222]]
    predicted = apply(held_out, np.array(transform["source_to_target"])[:2])
    np.testing.assert_allclose(predicted, apply(held_out), rtol=0, atol=1e-7)

    tool.parameters["min_inlier_ratio"] = 0.75
    rejected = tool.execute({"matches": record})
    assert rejected and not rejected.passed
    assert rejected.outputs["transform"] is NO_VALUE
    assert rejected.outputs["fit"]["inlier_mask"] == fit["inlier_mask"]
    assert rejected.fail_reasons[0]["code"] == "insufficient_line_consensus"


@pytest.mark.parametrize(
    "segments",
    [
        [[[10, y], [300, y]] for y in (20, 50, 75, 110, 145)],
        [[[50, 60], end] for end in ([180, 60], [200, 98], [110, 180], [32, 102])],
        [[[18, 20], [300, 20]], [[90, 41], [55, 140]]],
        [],
    ],
)
def test_parallel_concurrent_and_insufficient_matches_do_not_publish(segments):
    source = np.asarray(segments).reshape(-1, 2, 2)
    tool = builtin_registry().create(TYPE, parameters={"min_inliers": 3})
    result = tool.execute({"matches": match_record(source, apply(source))})
    assert result and not result.passed, tool.error
    assert result.outputs["transform"] is NO_VALUE
    assert not any(result.outputs["fit"]["inlier_mask"])
    reason = "degenerate_lines" if len(source) >= 3 else "too_few_lines"
    assert result.fail_reasons[0]["code"] == reason


def test_malformed_endpoints_and_inconsistent_context_are_diagnostic():
    tool = builtin_registry().create(TYPE)
    source = np.array([[[30, 60], [30, 60]]])
    record = match_record(source, apply(source))
    assert tool.execute({"matches": record}) is None
    assert "distinct endpoints" in tool.error
    record["train_size"] = [476, 312]
    assert tool.execute({"matches": record}) is None
    assert "Spatial payload dimensions" in tool.error


@pytest.mark.local_examples
def test_saved_pipeline_rejects_native_false_matches_and_transfers_held_out_marks():
    graph = Graph.load(EXAMPLE / "line_registration.json", builtin_registry())
    graph.set_branch_workers(2)
    try:
        graph.run()
        truth = json.loads((EXAMPLE / "assets/truth.json").read_bytes())
        matcher = graph.blocks["match"]
        tool = graph.blocks["fit"]
        result = tool.last_result
        assert result and result.passed, tool.error
        pairs = matcher.last_result.outputs["matches"]
        fit = result.outputs["fit"]
        mask = np.array(fit["inlier_mask"])
        assert result.outputs["inliers"] == 21
        assert int((~mask).sum()) == 3
        assert fit["rms_pixels"] < 0.22
        known_endpoints = apply(pairs["query_segments"], np.asarray(truth["affine"]))
        found = np.asarray(pairs["train_segments"])
        endpoint_gap = np.minimum(
            np.linalg.norm(known_endpoints - found, axis=2).max(1),
            np.linalg.norm(known_endpoints - found[:, ::-1], axis=2).max(1),
        )
        assert endpoint_gap[mask].max() > 3.5
        marks = np.asarray(graph.blocks["marks"].last_result.outputs["points"])
        assert np.linalg.norm(marks - truth["train_marks"], axis=1).max() < 0.15
        review = graph.blocks["review"].last_result
        assert review.outputs["info"]["inliers"] == 21
        assert set(review.drawings) == {"Inlier matches", "Outlier matches"}
        warp = graph.blocks["warp"].last_result
        assert warp.outputs["image"].shape == (266, 368)
    finally:
        graph.close()
