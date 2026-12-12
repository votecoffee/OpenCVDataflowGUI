"""Native LOGOS spatial support, original row identity, and saved vocabularies."""

import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/opencv tools/logos_visual_words"
TYPE = "inspect.match_logos"
MODEL = json.loads((EXAMPLE / "assets/codebook.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def registry():
    return builtin_registry()


def feature_record(points, rows, model=MODEL):
    return {
        "model": "opencv_visual_features_v1",
        "extractor": model["extractor"],
        "image_size": [480, 336],
        "points": points.tolist(),
        "keypoint_geometry": [[12.0, 15.0] for _ in points],
        "descriptors": rows.tolist(),
    }


@pytest.mark.parametrize("method", ("sift", "orb"))
def test_native_parity_keeps_feature_ids_after_rejecting_distant_words(registry, method):
    model = MODEL
    if method == "orb":
        codebook = EXAMPLE.parent / "visual_words/assets/codebook-orb.json"
        model = json.loads(codebook.read_text(encoding="utf-8"))
    points = np.random.default_rng(78).integers(35, 240, (13, 2))
    vectors = np.asarray(model["centers"])[:13].copy()
    vectors[3] = 2048 if method == "sift" else 255
    query = feature_record(points, vectors, model)
    shift = np.array([12, -10])
    train = feature_record((points + shift)[::-1], vectors[::-1], model)
    matcher = registry.create(TYPE, parameters={"max_word_distance": 0.0})
    clock = TicketClock("logos")
    query_ticket = clock.issue("query")
    qframe, tframe = frame([480, 336], "query"), frame([480, 336], "train")
    result = matcher.execute(
        {
            "query": ValuePacket(query, {"ticket": query_ticket, "spatial": qframe}),
            "train": ValuePacket(train, {"ticket": clock.issue("train"), "spatial": tframe}),
            "model": model,
        }
    )
    assert result and result.passed, matcher.error

    query_ids = [i for i in range(len(points)) if i != 3]
    train_ids = list(reversed(query_ids))
    keys = [
        [cv2.KeyPoint(float(x), float(y), 12.0, 15.0) for x, y in array[ids]]
        for array, ids in (
            (points, query_ids),
            ((points + shift)[::-1], [12 - i for i in train_ids]),
        )
    ]
    native = cv2.xfeatures2d.matchLOGOS(*keys, query_ids, train_ids)
    expected = sorted((query_ids[m.queryIdx], 12 - train_ids[m.trainIdx]) for m in native)
    record = result.outputs["matches"]
    actual = [(row["query_index"], row["train_index"]) for row in record["matches"]]
    assert len(actual) == len(expected) == 12
    assert actual == expected
    assert all(
        row["distance"] == 0 and row["word_id"] == row["query_index"] for row in record["matches"]
    )
    assert record["query_points"] == [query["points"][i] for i, _ in expected]
    assert record["train_points"] == [train["points"][j] for _, j in expected]
    assert result.outputs["report"]["metric"] == ("l2" if method == "sift" else "hamming")
    assert result.outputs["report"]["query_assigned"] == 12
    assert record["query_context"]["spatial"] == qframe
    assert record["train_context"]["spatial"] == tframe
    assert result.payloads["matches"]["ticket"] == query_ticket


def test_small_keypoint_sets_and_missing_geometry_are_contained(registry, monkeypatch):
    def unexpected(*args):
        pytest.fail("Invalid data reached native LOGOS")

    monkeypatch.setattr(cv2.xfeatures2d, "matchLOGOS", unexpected)
    centers = np.asarray(MODEL["centers"])
    first = feature_record(np.full((5, 2), 30), centers[:5])
    second = feature_record(np.full((8, 2), 50), centers[:8])
    block = registry.create(TYPE)
    inputs = {"query": first, "train": second, "model": MODEL}
    result = block.execute(inputs)
    assert result and not result.passed, block.error
    assert result.outputs["matches"]["matches"] == []
    assert result.outputs["count"] == 0
    assert result.outputs["report"]["status"] == "insufficient keypoints"
    assert result.fail_reasons[0]["code"] == "too_few_logos_matches"
    first.pop("keypoint_geometry")
    assert block.execute(inputs) is None
    assert "aligned keypoint" in block.error
    first["keypoint_geometry"] = [[0.0, 15.0]] * 5
    assert block.execute(inputs) is None
    assert "outside LOGOS limits" in block.error


def test_candidate_budget_and_model_identity_check(registry, monkeypatch):
    def unexpected(*args):
        pytest.fail("Over-limit candidates reached native LOGOS")

    monkeypatch.setattr(cv2.xfeatures2d, "matchLOGOS", unexpected)
    rows = np.repeat(np.asarray(MODEL["centers"])[:1], 8, axis=0)
    points = np.random.default_rng(42).integers(25, 200, (8, 2))
    query, train = (feature_record(points + i, rows) for i in (0, 12))
    matcher = registry.create(TYPE, parameters={"max_candidates": 60})
    assert matcher.execute({"query": query, "train": train, "model": MODEL}) is None
    assert "Too many same-word pairs" in matcher.error
    different = deepcopy(train)
    different["extractor"]["settings"]["max_features"] -= 1
    assert matcher.execute({"query": query, "train": different, "model": MODEL}) is None
    assert "Feature settings differ" in matcher.error


@pytest.mark.parametrize("profile", ("debug", "lean"))
def test_example_verifies_same_panel_and_rejects_lookalike(registry, profile):
    for case, expected, count in (("matching", True, 63), ("lookalike", False, 4)):
        graph = Graph.load(EXAMPLE / f"{case}_panel.json", registry)
        try:
            graph.set_run_profile(profile)
            graph.set_branch_workers(3)
            graph.run()
            block = graph.blocks["logos"]
            result = block.last_result
            assert result and result.passed is expected, block.error
            assert result.outputs["count"] == count
            assert result.outputs["report"]["codebook_revision"] == MODEL["revision"]
            assert graph.blocks["judgment"].last_result.final_judgment is expected
            assert graph.blocks["review"].last_result.outputs["info"]["pairs"] == count
            assert block_entry(block).path[:2] == ("OpenCV", "Extra 2D Features (xfeatures2d)")
            if expected:
                verify_fixture_geometry(graph, result.outputs)
        finally:
            graph.close()


def verify_fixture_geometry(graph, result):
    query, train = [
        graph.blocks[f"{role}_features"].last_result.outputs["features"]
        for role in ("query", "train")
    ]
    # Independent nearest-word baseline and known query-to-train translation.
    centers = np.asarray(MODEL["centers"])
    descriptors = (np.asarray(record["descriptors"]) for record in (query, train))
    ids = [
        np.argmin(np.sum((rows[:, None, :] - centers) ** 2, axis=2), axis=1) for rows in descriptors
    ]
    predicted = np.asarray(query["points"]) + [12, -10]
    train_points = np.asarray(train["points"])
    distances = np.linalg.norm(predicted[:, None, :] - train_points[None, :, :], axis=2)
    candidates = np.equal.outer(*ids)
    assert int(candidates.sum()) == result["report"]["candidate_pairs"] == 10219
    assert np.count_nonzero(candidates & (distances <= 2.0)) == 398
    pairs = result["matches"]["matches"]
    assert all(candidates[row["query_index"], row["train_index"]] for row in pairs)
    assert sum(distances[row["query_index"], row["train_index"]] <= 2.0 for row in pairs) == 60
    fit = graph.blocks["fit"].last_result.outputs["transform"]
    expected = [[1, 0, 12], [0, 1, -10], [0, 0, 1]]
    np.testing.assert_allclose(fit["source_to_target"], expected, atol=0.01)
