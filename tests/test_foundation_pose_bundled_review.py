"""Replay public FoundationPose captures through the bundled Results dialog."""

import hashlib
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/foundation_pose"
PACKAGE = "opencv_simple_foundation_pose"
pytestmark = [
    pytest.mark.local_examples,
    pytest.mark.skipif(
        os.environ.get("OPENCV_DATAFLOW_TEST_FOUNDATION_POSE") != "1",
        reason="Set OPENCV_DATAFLOW_TEST_FOUNDATION_POSE=1 with the worker and weights",
    ),
]


def _wait_for(app, ready, message, *, seconds=60):
    deadline = time.monotonic() + seconds
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(0.01)


def _training_opened(*args, **kwargs):
    pytest.fail("Reading completed FoundationPose results opened setup/training")


@pytest.mark.parametrize("case", ("held_out_frame13", "wrong_object"))
def test_bundled_foundation_pose_completed_review(app, tmp_path, monkeypatch, case):
    for key in ("SIMPLE_FOUNDATION_POSE_PYTHON", "SIMPLE_FOUNDATION_POSE_MODELS"):
        assert os.environ.get(key) and Path(os.environ[key]).exists(), f"Set {key}"
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    saved = tmp_path / "relocated.json"
    try:
        source = Graph.load(EXAMPLES / case / "run_project.json", window.registry)
        try:
            source.save(saved)
        finally:
            source.close()
        original = saved.read_bytes()
        window.open_path(saved)
        block = window.graph.blocks["pose"]
        capture = window.graph.blocks["capture"]
        module = importlib.import_module(type(block).__module__)
        wheel_name, checksum = BUNDLES[PACKAGE]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(module.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == checksum
        recipe = (tmp_path / block.parameters["recipe_path"]).read_bytes()
        assert hashlib.sha256(recipe).hexdigest() == block.parameters["sha256"]
        for key in ("capture_path", "coarse_path"):
            asset = Path(capture.parameters[key])
            assert not asset.is_absolute()
            assert (tmp_path / asset).read_bytes() == (EXAMPLES / case / asset).read_bytes()

        window.show()
        window.scene.nodes[block.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)
        app.processEvents()
        monkeypatch.setattr(type(block), "create_plugin_dialog", _training_opened)
        assert inspector.plugin_review_button.isVisible()
        inspector.plugin_review_button.click()
        review = inspector._plugin_review_dialog
        assert review is not None and not review.isModal()
        review.capture_button.click()
        assert review.frozen is None and not review.export_button.isEnabled()
        assert block._client is None

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None, "FoundationPose run timed out", seconds=240)
        assert block.state == "fail", block.error or warnings
        assert review is inspector._plugin_review_dialog
        assert review.frozen is None
        output = block.last_result.outputs
        row, = window.graph.filmstrip.snapshot()
        assert row["state"] == "fail"
        assert row["override"] is not None and row["thumbnail"]
        report = output["report"]
        assert output["accepted_count"] == 0 and output["pose"] is NO_VALUE
        assert report["capture_id"] == capture.parameters["capture_id"]
        assert report["execution"]["initialization"] == "supplied_coarse_poses"
        assert report["execution"]["score_calls"] == 1
        assert len(report["candidates"]) == 2

        client = block._client
        process = client.process
        assert process.poll() is None
        original_call = client.call
        operations = []

        def read_only(operation, *args, **kwargs):
            assert operation in (
                "capture_completed", "capture_completed_candidate", "capture_completed_graphics",
            )
            operations.append(operation)
            return original_call(operation, *args, **kwargs)

        monkeypatch.setattr(client, "call", read_only)
        review.capture_button.click()
        _wait_for(app, lambda: review.pending is None, "Completed capture did not finish")
        frozen = review.frozen
        assert frozen is not None, review.status.text()
        assert frozen.recipe_bytes == recipe and not frozen.bundle.passed
        assert frozen.report == report
        assert operations == [
            "capture_completed",
            "capture_completed_candidate",
            "capture_completed_candidate",
            "capture_completed_graphics",
        ]
        assert len(frozen.arrays["supplied_initial"]) == 2
        with np.load(tmp_path / capture.parameters["capture_path"], allow_pickle=False) as source:
            for key in ("rgb", "depth", "camera", "mask"):
                np.testing.assert_array_equal(frozen.arrays[key], source[key])
        np.testing.assert_array_equal(frozen.graphics["overlay_rgb"], output["overlay"])
        np.testing.assert_array_equal(frozen.graphics["review_xyz"], output["cloud"].points)
        np.testing.assert_array_equal(frozen.graphics["review_rgb"], output["cloud"].colors)

        window.graph.close()
        assert client.process is None and process.poll() is not None
        assert review.table.rowCount() == 2
        for row, candidate in enumerate(report["candidates"]):
            review.table.selectRow(row)
            assert review.index() == row
            assert review.table.item(row, 1).text() == str(candidate["id"])
            assert review.table.item(row, 3).text() == f"{candidate['raw_logit']:.5g}"
            assert review.cloud.flyaround.isEnabled()
            assert not review.cohort.image_item.pixmap().isNull()
            review.sample.setValue(1)
            assert json.loads(review.sample_info.text()) == frozen.sample(row, 1)

        exported = tmp_path / "frozen"
        review.start_export(exported)
        _wait_for(app, lambda: review.pending is None, "Frozen export did not finish")
        receipt = json.loads((exported / "review.json").read_bytes())
        assert receipt["publication"]["passed"] is False
        assert receipt["identity"] == frozen.record.identity
        assert (exported / "executed.sfp").read_bytes() == recipe
        assert len(operations) == 4 and saved.read_bytes() == original
        assert not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible(), "Editor did not close")
