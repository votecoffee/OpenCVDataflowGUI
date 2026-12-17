"""Replay observed pallet surfaces through the bundled Results action."""

import copy
import hashlib
import importlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QPushButton

from opencv_dataflow.app import MainWindow
from opencv_dataflow.cloud_io import read_cloud
from opencv_dataflow.core import Graph
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES

PALLETIZER = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/palletizer"
CASE = PALLETIZER / "occupancy_comparison"
PACKAGE = "opencv_simple_palletizer"
SLOTS = [f"L01-R01-C{column:02}" for column in range(1, 6)]


def _wait_for(app, ready, message):
    deadline = time.monotonic() + 30
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(0.01)


def _forbid(*args, **kwargs):
    pytest.fail("Review attempted to process a scan, recompute occupancy, or open teaching")


def _observation_rows(dialog):
    return [
        tuple(dialog.table.item(row, col).text() for col in range(dialog.table.columnCount()))
        for row in range(dialog.table.rowCount())
    ]


@pytest.mark.local_examples
@pytest.mark.parametrize("settings_changed", [False, True], ids=["comparison", "changed-limits"])
def test_bundled_palletizer_observed_occupancy_review(app, monkeypatch, tmp_path, settings_changed):
    moved = tmp_path / "moved"
    shutil.copytree(CASE, moved)
    saved = tmp_path / "saved" / "project.json"
    saved.parent.mkdir()
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    try:
        graph = Graph.load(moved / "project.json", window.registry)
        try:
            graph.save(saved)
        finally:
            graph.close()
        original = saved.read_bytes()
        window.open_path(saved)
        pallet = window.graph.blocks["palletizer"]
        module = importlib.import_module(type(pallet).__module__)
        wheel_name, checksum = BUNDLES[PACKAGE]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(module.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == checksum

        window.show()
        window.scene.nodes[pallet.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)
        app.processEvents()

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None, "First scan did not finish")
        assert pallet.state == "pass", pallet.error
        baseline_report = pallet.last_result.outputs["report"]
        assert baseline_report["candidate_sequence"] == [SLOTS[0]]
        assert not baseline_report["motion_checked"] and not baseline_report["motion_executed"]
        cloud = pallet.last_result.outputs["layout"]
        assert cloud.metadata["measured_display_points"] == 180

        assert inspector.plugin_review_button.isVisible()
        inspector.plugin_review_button.click()
        review = inspector._plugin_review_dialog
        assert review is not None and not review.isModal()
        assert "180 source points" in review.summary_label.text()
        before_rows = _observation_rows(review)
        assert before_rows[0][:4] == (SLOTS[0], "Empty", "0", "36")
        assert before_rows[4][-1] == "Declared block · Visible support"
        review.pin_button.click()
        baseline = review.baseline
        assert baseline is review.current and not review.compare_button.isEnabled()

        if settings_changed:
            pallet.parameters["minimum_observed_coverage"] = .75
        window.start_run(False)
        _wait_for(app, lambda: window.runner is None, "Second scan did not finish")
        assert pallet.state == "pass", pallet.error
        assert "frozen" in review.status.text()
        assert review.current is baseline
        assert _observation_rows(review) == before_rows
        latest_report = copy.deepcopy(pallet.last_result.outputs["report"])
        parameters = copy.deepcopy(pallet.parameters)
        assert latest_report["occupancy_observation"]["source_points"] == 144
        assert latest_report["slots"][3]["state"] == "unknown"

        monkeypatch.setattr(type(pallet), "process", _forbid)
        monkeypatch.setattr(type(pallet), "create_plugin_dialog", _forbid)
        monkeypatch.setattr(module, "observe_occupancy", _forbid)
        review.capture_button.click()
        assert review.current.execution_count == baseline.execution_count + 1
        assert _observation_rows(review)[3] == (
            SLOTS[3], "Unknown", "0", "0", "0", "0", "No returns in the footprint",
        )
        review.compare_button.click()
        comparison = review.comparison_dialog
        if settings_changed:
            assert comparison is None
            assert "height or coverage settings changed" in review.status.text()
        else:
            assert comparison is not None and comparison.viewer.flyaround.isEnabled()
            document = comparison.comparison.document
            assert document["counts"] == dict(added=1, removed=1, unchanged=1, unknown=1, blocked=1)
            assert document["first_preview_slot"] == SLOTS[0]
            assert document["expected_first_change"] == document["observed_first_change"] == "added"
            assert document["other_changed_slots"] == [SLOTS[1]]
            assert document["baseline"]["completion_id"] != document["current"]["completion_id"]
            assert document["slots"][SLOTS[3]]["current"]["observed_cells"] == 0
            comparison.only_changes.setChecked(True)
            assert comparison.visible == SLOTS[:2]
            comparison.table.setCurrentCell(1, 0)
            assert "Support surface revealed" in comparison.details.text()
            assert comparison.viewer.cloud.metadata["selected_slot"] == SLOTS[1]
            cloud = comparison.viewer.cloud

            monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
            export_button = next(
                button for button in comparison.findChildren(QPushButton)
                if button.text().startswith("Export comparison")
            )
            export_button.click()
            folder, = tmp_path.glob("pallet-comparison-*")
            report = json.loads((folder / "comparison.json").read_bytes())
            assert report == json.loads(json.dumps(dict(document, selected_slot=SLOTS[1])))
            exported = read_cloud(folder / "pallet-changes.ply")
            assert (exported.units, exported.frame) == ("m", "pallet_demo")
            np.testing.assert_allclose(exported.points, cloud.points, atol=1e-7, rtol=0)
            np.testing.assert_array_equal(exported.colors, cloud.colors)

        review.clear_button.click()
        assert review.baseline is None and review.comparison_dialog is None
        assert not review.compare_button.isEnabled()
        assert pallet.parameters == parameters
        assert pallet.last_result.outputs["report"] == latest_report
        assert saved.read_bytes() == original and not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible(), "Editor did not close")
