"""Check Cellpose selection, the checkpoint pin, and optional native inference."""

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.cellpose_blocks import CellposeSegment
from opencv_dataflow.cellpose_worker import snapshot
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/custom tools/cellpose_nuclei"


def test_checkpoint_snapshot_checks_exact_bytes(tmp_path):
    source = tmp_path / "fixture"
    source.write_bytes(b"model bytes")
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        snapshot(source, tmp_path / "wrong", "0" * 64)
    pin = hashlib.sha256(source.read_bytes()).hexdigest()
    target = tmp_path / "copy"
    assert snapshot(source, target, pin) == {"sha256": pin, "bytes": 11}
    assert source.read_bytes() == target.read_bytes()


def test_selection_keeps_entire_instances_and_native_ids(monkeypatch, tmp_path):
    model = tmp_path / "fixture"
    model.write_bytes(b"fixture")
    source = np.zeros((20, 30), np.uint8)
    labels = np.zeros(source.shape, np.int32)
    labels[2:10, 2:10] = 3
    labels[4:12, 20:28] = 7
    mask = np.zeros(source.shape, np.uint8)
    mask[2:10, 2:6] = 255
    mask[4:12, 20:22] = 255

    def worker(image, settings, timeout):
        np.testing.assert_array_equal(image, source)
        assert settings["model_path"] == str(model)
        return labels, NO_VALUE, NO_VALUE, {"device": "cpu"}

    monkeypatch.setattr("opencv_dataflow.cellpose_blocks._worker", worker)
    block = CellposeSegment(
        parameters={"model_path": str(model), "model_sha256": "a" * 64, "minimum_instances": 2}
    )
    result = block.execute({"image": source, "mask": mask})
    assert result.outputs["labels"].dtype == np.int32
    assert set(np.unique(result.outputs["labels"])) == {0, 3}
    assert np.count_nonzero(result.outputs["mask"]) == 64
    assert result.outputs["count"] == 1
    assert result.outputs["report"]["native_count"] == 2
    assert not result.passed
    assert len(result.drawings["Cellpose instances"].objects) == 1


def match_instances(truth, detected):
    truth_ids, ti = np.unique(truth, return_inverse=True)
    detected_ids, di = np.unique(detected, return_inverse=True)
    ti, di = ti.ravel(), di.ravel()
    stride = len(detected_ids)
    overlap = np.bincount(ti * stride + di, minlength=len(truth_ids) * stride)
    overlap = overlap.reshape(len(truth_ids), stride)
    union = overlap.sum(axis=0)[None, :] + overlap.sum(axis=1)[:, None] - overlap
    similarities = (overlap / union)[truth_ids != 0][:, detected_ids != 0]
    rows, columns = linear_sum_assignment(similarities, maximize=True)
    return similarities[rows, columns]


@pytest.mark.skipif(
    os.environ.get("OPENCV_DATAFLOW_TEST_CELLPOSE") != "1",
    reason="Enable for the separately installed runtime and full checkpoint",
)
def test_bbbc039_crop_runs_native_cellpose_and_matches_manual_instances():
    graph = Graph.load(EXAMPLE / "cellpose_nuclei.json", builtin_registry())
    try:
        if checkpoint := os.environ.get("OPENCV_DATAFLOW_TEST_CELLPOSE_WEIGHTS"):
            graph.blocks["segment"].parameters["model_path"] = checkpoint
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks()), {
            block.id: block.error for block in graph.processing_blocks()
        }
        result = graph.blocks["segment"].last_result
        report = result.outputs["report"]
        assert report["device"] == "cpu" and report["architecture"] == "sam_vitl"
        assert report["backend_version"] == "4.2.1.1"
        assert result.payloads["labels"]["ticket"]["value"] == "nuclei.png"
        output = result.outputs["labels"]
        assert output.dtype == np.int32 and output.shape == (224, 224)
        assert result.outputs["flow_color"].shape == (224, 224, 3)
        assert result.outputs["cell_score"].shape == output.shape
        assert len(result.drawings["Cellpose instances"].objects) == result.outputs["count"]
        truth = cv2.imread(str(EXAMPLE / "assets/labels.png"), cv2.IMREAD_UNCHANGED)
        scores = match_instances(truth, output)
        tp = int(np.count_nonzero(scores >= 0.5))
        print(f"BBBC039: {result.outputs['count']} detected; {tp}/30 matched at IoU >= 0.5")
        assert tp >= 15
        assert graph.blocks["reference"].last_result.outputs["count"] == 30
        assert graph.blocks["measured"].last_result.outputs["count"] == result.outputs["count"]
    finally:
        graph.close()
