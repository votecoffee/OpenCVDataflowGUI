"""Qualify BING box/score alignment, selection, and the pinned fixture."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.bing_objectness import MODEL_DIR, MODEL_FILES, select_proposals
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

EXAMPLE = Path(__file__).parents[1] / "examples/opencv tools/bing_objectness"


def iou(box, truth):
    left, top = max(box[0], truth[0]), max(box[1], truth[1])
    right = min(box[0] + box[2], truth[0] + truth[2])
    bottom = min(box[1] + box[3], truth[1] + truth[3])
    common = max(0, right - left) * max(0, bottom - top)
    return common / (box[2] * box[3] + truth[2] * truth[3] - common)


@pytest.mark.local_examples
def test_saved_project_matches_paired_native_boxes_and_recovers_fixture(tmp_path):
    graph = Graph.load(EXAMPLE / "bing_objectness.json", builtin_registry())
    graph.set_branch_workers(2)
    graph.set_run_profile("debug")
    try:
        graph.run()
        source = graph.blocks["source"].last_result.outputs["image"]
        native = cv2.saliency.ObjectnessBING_create()
        native.setTrainingPath(str(MODEL_DIR))
        native.setBBResDir(str(tmp_path))
        ok, boxes = native.computeSaliency(source)
        assert ok
        scores = native.getobjectnessValues()
        h, w = source.shape[:2]
        source_ticket = graph.blocks["source"].last_result.payloads["image"]["ticket"]
        truth = json.loads((EXAMPLE / "assets/truth.json").read_bytes())["xywh"]
        for ordering in ("model_order", "native_score"):
            tool = graph.blocks[ordering]
            result = tool.last_result
            assert result and result.passed, tool.error
            assert result.outputs["report"]["native_count"] == len(boxes) > 128
            assert result.outputs["count"] == 128
            assert result.payloads["proposals"]["ticket"] == source_ticket
            assert result.outputs["collection"]["image_size"] == [w, h]
            assert result.outputs["collection"]["context"]["spatial"]
            np.testing.assert_array_equal(result.outputs["image"], source)
            assert len(result.drawings["BING proposals"].objects) == 12
            selected = result.outputs["proposals"]
            indices = range(len(boxes))
            if ordering == "native_score":
                indices = sorted(indices, key=lambda i: scores[i], reverse=True)
            for row, index in zip(selected, list(indices)[:128], strict=True):
                left, top, right, bottom = map(int, boxes.reshape(-1, 4)[index])
                assert row["bounds"] == [left - 1, top - 1, right - left + 1, bottom - top + 1]
                assert row["native_rank"] == index + 1
                assert row["score"] == scores[index]
            best_ious = [max(iou(row["bounds"], part) for row in selected) for part in truth]
            if ordering == "model_order":
                assert any(row["bounds"][0] + row["bounds"][2] == w for row in selected)
                assert any(row["bounds"][1] + row["bounds"][3] == h for row in selected)
                assert min(best_ious) >= 0.50
            else:
                assert max(best_ious) < 0.50
    finally:
        graph.close()


def test_proposal_filter_clips_coordinates_skips_collapsed_boxes_and_preserves_ties():
    boxes = np.array([[0, -5, 6, 7], [9, 4, 20, 14], [16, 1, 19, 5], [3, 3, 5, 5]], np.int32)
    scores = np.array([7, 7, 9, 6], np.float32)
    mask = np.ones((10, 12), np.uint8)
    mask[:, :6] = 0
    _, filtered = select_proposals(boxes, scores, 12, 10, mask, "native_score", 7, 3)
    assert filtered == [{"rank": 1, "native_rank": 2, "bounds": [8, 3, 4, 7], "score": 7.0}]

    _, ordered = select_proposals(boxes, scores, 12, 10, None, "native_score", 7, 3)
    assert [row["native_rank"] for row in ordered] == [1, 2]
    assert ordered[0]["bounds"] == [0, 0, 6, 7]


def test_training_assets_fail_early_and_recover_after_restoration(tmp_path):
    block = builtin_registry().create(
        "inspect.bing_objectness",
        parameters={
            "training_path": str(tmp_path),
            "max_boxes": 3,
            "preview_count": 0,
        },
    )
    image = np.zeros((96, 120), np.uint8)
    cv2.rectangle(image, (25, 12), (75, 67), 255, -1)
    assert block.execute({"image": image}) is None
    assert "model file is missing" in block.error
    for name in MODEL_FILES:
        shutil.copyfile(MODEL_DIR / name, tmp_path / name)
    first = next(iter(MODEL_FILES))
    (tmp_path / first).write_bytes(b"invalid")
    assert block.execute({"image": image}) is None
    assert "differs from the qualified" in block.error
    shutil.copyfile(MODEL_DIR / first, tmp_path / first)
    result = block.execute({"image": image})
    assert result and result.passed, block.error
    assert result.outputs["count"] == 3
    assert not result.drawings
    np.testing.assert_array_equal(result.outputs["image"], image)

    assert block.execute({"image": np.zeros((15, 120), np.uint8)}) is None
    assert "16–4096 pixels" in block.error
