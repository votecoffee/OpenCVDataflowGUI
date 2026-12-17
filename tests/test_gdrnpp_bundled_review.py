"""Qualify the bundled native Results action with the optional real GDRNPP worker."""

import hashlib
import importlib
import io
import json
import os
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/gdrnpp"
PACKAGE = "opencv_simple_gdrnpp"
pytestmark = [
    pytest.mark.local_examples,
    pytest.mark.skipif(
        os.environ.get("OPENCV_DATAFLOW_TEST_GDRNPP") != "1",
        reason="Set OPENCV_DATAFLOW_TEST_GDRNPP=1 and supply the isolated worker and checkpoint",
    ),
]


def _wait_for(app, ready, message):
    deadline = time.monotonic() + 200
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail(message)
        # Keep the editor responsive while allowing Python worker threads to progress.
        time.sleep(0.01)


def _training_opened(*args, **kwargs):
    pytest.fail("Reading completed GDRNPP results opened setup/training")


@pytest.mark.parametrize(("case", "candidate_count", "accepted"), [
    ("accepted_parts", 5, 1),
    ("rejected_part", 1, 0),
])
def test_bundled_gdrnpp_completed_review(
    app, tmp_path, monkeypatch, case, candidate_count, accepted,
):
    for key in ("SIMPLE_GDRNPP_PYTHON", "SIMPLE_GDRNPP_MODELS"):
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
        block = window.graph.blocks["locate"]
        module = importlib.import_module(type(block).__module__)
        wheel_name, checksum = BUNDLES[PACKAGE]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(module.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == checksum
        recipe = tmp_path / block.parameters["recipe_path"]
        expected_recipe = recipe.read_bytes()
        assert hashlib.sha256(expected_recipe).hexdigest() == block.parameters["sha256"]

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
        _wait_for(app, lambda: window.runner is None, "GDRNPP did not complete Run once")
        assert block.state == ("pass" if accepted else "fail"), block.error or warnings
        assert inspector._plugin_review_dialog is review
        assert review.frozen is None
        output = block.last_result.outputs
        assert output["accepted_count"] == accepted
        assert (output["pose"] is not NO_VALUE) is bool(accepted)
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
        assert operations == [
            "capture_completed",
            *(["capture_completed_candidate"] * candidate_count),
            "capture_completed_graphics",
        ]
        assert review.table.rowCount() == candidate_count
        assert frozen.report["worker"]["inference_request_count"] == 1
        assert frozen.bundle.passed is bool(accepted)
        assert frozen.recipe_bytes == expected_recipe
        assert frozen.bundle.outputs["report"].value == output["report"]
        np.testing.assert_array_equal(frozen.graphics["overlay"], output["overlay"])
        np.testing.assert_array_equal(frozen.graphics["points"], output["cloud"].points)
        with ZipFile(recipe) as archive:
            for key in ("rgb", "depth"):
                expected = np.load(io.BytesIO(archive.read(f"{key}.npy")), allow_pickle=False)
                np.testing.assert_array_equal(frozen.arrays[key], expected)

        window.graph.close()
        assert client.process is None and process.poll() is not None
        for row, evidence in enumerate(frozen.candidates):
            review.table.selectRow(row)
            assert review.index() == row
            assert review.cloud.flyaround.isEnabled()
            assert review.table.item(row, 1).text() == frozen.report["candidates"][row]["id"]
            review.evidence_filter.setCurrentIndex(review.evidence_filter.findData("unknown"))
            np.testing.assert_array_equal(review.sample_rows, np.flatnonzero(~evidence["known"]))
            review.evidence_filter.setCurrentIndex(0)
            np.testing.assert_array_equal(review.sample_rows, np.arange(len(evidence["points"])))

        exported = tmp_path / "frozen"
        review.start_export(exported)
        _wait_for(app, lambda: review.pending is None, "Frozen export did not finish")
        receipt = json.loads((exported / "review.json").read_bytes())
        assert receipt["publication"]["passed"] is bool(accepted)
        assert receipt["identity"] == frozen.record.identity
        assert len(operations) == candidate_count + 2
        assert (exported / "executed.gdrnpp").read_bytes() == expected_recipe
        assert block.parameters["models_dir"] == "" and saved.read_bytes() == original
        assert not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible(), "Editor did not close")
