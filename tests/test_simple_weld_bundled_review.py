"""Open complete and partial weld receipts through the bundled Results action."""

import hashlib
import importlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog

from opencv_dataflow.app import MainWindow
from opencv_dataflow.cloud_io import read_cloud
from opencv_dataflow.core import Graph
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES

CASE = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/weld/lap_seam"
PACKAGE = "opencv_simple_weld"


def _wait_for(app, ready, message):
    deadline = time.monotonic() + 30
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(0.01)


def _forbid(*args, **kwargs):
    pytest.fail("Completed review must not recalculate the layout or open recipe editing")


def _open_receipt(monkeypatch, dialog, receipt, recipe):
    responses = iter((receipt, recipe))
    with monkeypatch.context() as scoped:
        scoped.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(responses)), ""))
        dialog.open_button.click()


def _assert_export(dialog, destination, receipt, recipe, *, checked):
    folder = dialog.export_to(destination)
    assert (folder / "recipe.json").read_bytes() == recipe.read_bytes()
    assert (folder / "plan-receipt.json").read_bytes() == receipt.read_bytes()
    assert (folder / "process-timeline.png").is_file() is checked
    evidence = json.loads((folder / "review.json").read_bytes())
    assert evidence["snapshot_id"] == dialog.completion.snapshot_id
    assert evidence["receipt_sha256"] == hashlib.sha256(receipt.read_bytes()).hexdigest()
    assert evidence["selected_phase"] == "weld"
    assert evidence["passed"] is checked
    cloud = read_cloud(folder / "motion-preview.ply")
    expected = dialog.viewer.cloud
    assert (cloud.units, cloud.frame) == ("m", expected.frame)
    np.testing.assert_array_equal(cloud.points, expected.points)
    np.testing.assert_array_equal(cloud.colors, expected.colors)


@pytest.mark.local_examples
@pytest.mark.parametrize("recorded", [False, True], ids=["public-controls", "saved-simulation"])
def test_bundled_weld_review_uses_completed_layout(app, monkeypatch, tmp_path, recorded):
    moved = tmp_path / "moved"
    shutil.copytree(CASE, moved)
    checked = moved / "assets/review-checked.json"
    blocked = moved / "assets/review-blocked.json"
    recipe = moved / "recipe.json"
    expected_duration, expected_fraction = 11.3, "40.0%"
    if recorded:
        archive = os.environ.get("OPENCV_DATAFLOW_WELD_REVIEW_RECORDS")
        if not archive:
            pytest.skip("Set OPENCV_DATAFLOW_WELD_REVIEW_RECORDS to the saved weld simulations")
        approved = Path(archive) / "lap_plan_checked/assets"
        rejected = Path(archive) / "lap_plan_blocked/assets"
        assert (approved / "recipe.json").read_bytes() == (rejected / "recipe.json").read_bytes()
        checked, blocked = approved / "plan-receipt.json", rejected / "plan-receipt.json"
        recipe = approved / "recipe.json"
        expected_duration, expected_fraction = 27.849, "43.2%"

    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    target = tmp_path / "relocated.json"
    try:
        graph = Graph.load(moved / "project.json", window.registry)
        try:
            graph.save(target)
        finally:
            graph.close()
        saved = target.read_bytes()
        window.open_path(target)
        block = window.graph.blocks["weld"]
        integration = importlib.import_module(type(block).__module__)
        review_code = importlib.import_module(PACKAGE + ".workcell_review")
        wheel_name, sha256 = BUNDLES[PACKAGE]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(integration.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == sha256

        window.show()
        window.scene.nodes[block.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)
        window.start_run(False)
        _wait_for(app, lambda: window.runner is None, "Weld preview did not finish")
        assert block.state == "pass", block.error
        report = block.last_result.outputs["report"]
        assert report["seam_length_m"] == pytest.approx(0.18)
        assert not report["motion_checked"] and not report["motion_executed"]

        with monkeypatch.context() as frozen:
            frozen.setattr(type(block), "process", _forbid)
            frozen.setattr(type(block), "create_plugin_dialog", _forbid)
            frozen.setattr(integration, "preview", _forbid)
            frozen.setattr(review_code, "preview", _forbid)
            assert inspector.plugin_review_button.isVisible()
            inspector.plugin_review_button.click()
            dialog = inspector._plugin_review_dialog
            assert dialog is not None and not dialog.isModal()
            completion = dialog.completion
            assert completion.outputs["report"].value == report
            assert dialog.review is None and not dialog.export_button.isEnabled()

            _open_receipt(monkeypatch, dialog, checked, recipe)
            review = dialog.review
            assert review is not None and review.receipt["passed"], dialog.status.text()
            schedule = review.receipt["timeline"]
            assert schedule["planned_duration_s"] == pytest.approx(expected_duration, abs=0.001)
            gas, arc = schedule["gas_interval_s"], schedule["arc_interval_s"]
            assert gas[0] < arc[0] < arc[1] < gas[1]
            assert dialog.tabs.isTabEnabled(dialog.process_tab)
            assert not dialog.timeline.image_item.pixmap().isNull()
            weld_row = next(i for i, phase in enumerate(review.receipt["phases"])
                            if phase["name"] == "weld")
            dialog.phases.setCurrentCell(weld_row, 0)
            assert len(dialog.viewer.cloud.points) < len(dialog.full_cloud.points)
            _assert_export(dialog, tmp_path / "checked", checked, recipe, checked=True)

            reformatted = tmp_path / "other-recipe.json"
            reformatted.write_bytes(recipe.read_bytes() + b"\n")
            _open_receipt(monkeypatch, dialog, checked, reformatted)
            assert "matching recipe file" in dialog.status.text()
            assert dialog.review is review

            bad_data = dict(review.receipt, arc_requested=True)
            unsafe = tmp_path / "arc-requested.json"
            unsafe.write_text(json.dumps(bad_data), encoding="utf-8")
            _open_receipt(monkeypatch, dialog, unsafe, recipe)
            assert "Expected a plan-only receipt" in dialog.status.text()
            assert dialog.review is review

            _open_receipt(monkeypatch, dialog, blocked, recipe)
            assert dialog.review is not review and not dialog.review.receipt["passed"]
            assert not dialog.tabs.isTabEnabled(dialog.process_tab)
            assert dialog.timeline.image_item.pixmap().isNull()
            weld_row = dialog.phases.rowCount() - 1
            dialog.phases.setCurrentCell(weld_row, 0)
            assert dialog.phases.item(weld_row, 0).text() == "weld"
            assert dialog.phases.item(weld_row, 1).text() == "Rejected"
            assert dialog.phases.item(weld_row, 2).text() == expected_fraction
            colors = dialog.viewer.cloud.colors
            for mark in ("rejected", "partial_endpoint"):
                assert np.any(np.all(colors == review_code.LEGEND[mark], axis=1))
            _assert_export(dialog, tmp_path / "blocked", blocked, recipe, checked=False)

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None, "Second weld preview did not finish")
        assert dialog.completion is completion
        assert "Frozen completion" in dialog.identity.text()
        assert not dialog.review.receipt["passed"]
        dialog.capture.click()
        assert dialog.completion.execution_count == completion.execution_count + 1
        assert dialog.review is None and not dialog.export_button.isEnabled()
        assert target.read_bytes() == saved and not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible(), "Editor did not close")
