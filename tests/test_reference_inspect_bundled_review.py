"""Exercise the shipped completed-review dialog with real tote photographs."""

import hashlib
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Graph
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES

CASE = (
    Path(__file__).resolve().parents[1]
    / "examples/Simple Plugins/reference_inspect/tote_visibility"
)
PACKAGE = "opencv_simple_reference_inspect"


def _wait_for(app, ready):
    deadline = time.monotonic() + 40
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail("The editor did not publish the expected result")
        time.sleep(.01)


def _forbid(*args, **kwargs):
    pytest.fail("Completed review must use captured evidence")


@pytest.mark.local_examples
def test_bundled_reference_tote_review_distinguishes_visibility_from_occupancy(
    app, monkeypatch, tmp_path,
):
    original = CASE / "project.json"
    original_bytes = original.read_bytes()
    target = tmp_path / "relocated.json"
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    try:
        graph = Graph.load(original, window.registry)
        try:
            graph.save(target)
        finally:
            graph.close()
        saved = target.read_bytes()
        window.open_path(target)
        block = window.graph.blocks["inspection"]
        integration = importlib.import_module(type(block).__module__)
        wheel_name, checksum = BUNDLES[PACKAGE]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(integration.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == checksum
        pin = block.parameters["sha256"]
        recipe = target.parent / block.parameters["recipe_path"]
        assert hashlib.sha256(recipe.read_bytes()).hexdigest() == pin

        window.show()
        window.scene.nodes[block.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)
        window.start_run(False)
        _wait_for(app, lambda: window.runner is None)
        assert block.state == "pass", block.error

        monkeypatch.setattr(type(block), "create_plugin_dialog", _forbid)
        with monkeypatch.context() as frozen:
            frozen.setattr(integration, "load_model", _forbid)
            frozen.setattr(type(block._completed_review.model), "inspect", _forbid)
            assert inspector.plugin_review_button.isVisible()
            inspector.plugin_review_button.click()
            review = inspector._plugin_review_dialog
            assert review is not None and not review.isModal()
            clear = review.snapshot
            assert clear.record.recipe_sha256 == pin
            assert clear.inspection.report["defect_area"] == 3475
            review.pin_button.click()
            comparison = review.comparison_dialog
            assert comparison.comparison.report["state"] == "same_completion"
            assert not comparison.export_button.isEnabled()

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None)
        assert block.state == "fail", block.error
        assert review.snapshot is clear
        assert "frozen review stays unchanged" in review.status.text()
        with monkeypatch.context() as frozen:
            frozen.setattr(integration, "load_model", _forbid)
            frozen.setattr(type(block._completed_review.model), "inspect", _forbid)
            review.capture_button.click()
            loaded = review.snapshot
            assert loaded.inspection.report["defect_area"] == 81820
            assert loaded.source_sha256 != clear.source_sha256
            assert loaded.provenance["execution_count"] == clear.provenance["execution_count"] + 1
            result = comparison.comparison
            assert result.report["state"] == "compared"
            assert result.report["common_inspected_pixels"] == 187974
            counts = result.report["counts_reference_pixels"]
            assert counts["newly_flagged"] + counts["flagged_both"] == 81820
            assert counts["no_longer_flagged"] + counts["flagged_both"] == 3475
            compared = comparison.export_to(tmp_path / "compared")
            np.testing.assert_array_equal(
                np.load(compared / "change_labels.npy", allow_pickle=False), result.labels,
            )
            comparison_json = json.loads((compared / "comparison.json").read_bytes())
            assert comparison_json["current"]["original_recipe_sha256"] == pin
            assert not comparison_json["inspection_reexecuted"]

            review.preview_button.click()
            preview = review.preview_dialog
            preview.max_area.setText("100000")
            preview.run_button.click()
            _wait_for(app, lambda: preview.result is not None)
            proposed = preview.result.report
            assert not proposed["completed"]["inspection"]["passed"]
            assert proposed["preview"]["passed"] and proposed["preview"]["defect_area"] == 81820
            assert proposed["executed_limits"]["max_total_defect_area"] == 9398
            assert preview.export_button.isEnabled()
            output = preview.export_to(tmp_path / "preview")
            assert json.loads((output / "preview.json").read_bytes())["preview"]["passed"]

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None)
        assert block.state == "fail", block.error
        assert review.snapshot is loaded
        with monkeypatch.context() as frozen:
            frozen.setattr(integration, "load_model", _forbid)
            frozen.setattr(type(block._completed_review.model), "inspect", _forbid)
            review.capture_button.click()
            held = review.snapshot
            assert held.provenance["execution_count"] == loaded.provenance["execution_count"] + 1
            np.testing.assert_array_equal(held.source_pixels, clear.source_pixels)
            assert held.inspection.report["coverage"] == pytest.approx(260 / 531)
            assert not held.inspection.report["evaluated"]
            assert held.inspection.report["max_deviation"] is None
            assert held.inspection.report["failures"] == ["reference_coverage_below_minimum"]
            assert "NOT EVALUATED" in review.identity.text()
            assert not review.preview_button.isEnabled() and review.preview_dialog is None
            assert comparison.comparison.report["state"] == "not_evaluated"
            assert comparison.comparison.report["counts_reference_pixels"] is None
            assert comparison.comparison.labels is None
            held_export = comparison.export_to(tmp_path / "coverage-hold")
            assert json.loads((held_export / "comparison.json").read_bytes())["native_map"] is None
            assert not (held_export / "change_labels.npy").exists()

        statuses = window.graph.ticket_results.snapshot()["tickets"]
        assert [row["status"] for row in statuses] == ["final_pass", "final_fail", "final_fail"]
        assert target.read_bytes() == saved and original.read_bytes() == original_bytes
        assert hashlib.sha256(recipe.read_bytes()).hexdigest() == pin
        assert not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible())
