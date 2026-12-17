"""Review acquired SOFAST patterns and the two controlled replay failures."""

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

CASE = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/deflectometry/inspection"


def _wait_for(app, ready):
    deadline = time.monotonic() + 60
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail("The editor did not publish the expected SOFAST result")
        time.sleep(0.01)


def _forbid(*args, **kwargs):
    pytest.fail("Completed SOFAST review must use frozen observations and fit results")


@pytest.mark.local_examples
def test_bundled_sofast_phase_order_and_coverage_replay(app, monkeypatch, tmp_path):
    target = tmp_path / "relocated" / "project.json"
    target.parent.mkdir()
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    try:
        original = Graph.load(CASE / "project.json", window.registry)
        try:
            original.save(target)
        finally:
            original.close()
        saved = target.read_bytes()
        window.open_path(target)
        block = window.graph.blocks["deflect"]
        integration = importlib.import_module(type(block).__module__)
        wheel_name, checksum = BUNDLES["opencv_simple_deflectometry"]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(integration.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == checksum
        pin = block.parameters["sha256"]
        recipe = target.parent / block.parameters["recipe_path"]
        assert hashlib.sha256(recipe.read_bytes()).hexdigest() == pin

        source = window.graph.blocks["source"]
        for manifest in source.parameters["paths"]:
            copied = target.parent / manifest
            declaration = json.loads(copied.read_bytes())
            for asset in (*[row["image"] for row in declaration["frames"]], declaration["mask"]):
                original_asset = CASE / "assets" / asset
                assert (copied.parent / asset).read_bytes() == original_asset.read_bytes()
        window.show()
        window.scene.nodes[block.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None)
        assert block.state == "pass", block.error
        assert block.last_result.outputs["count"] == 114_356
        assert block.last_result.outputs["changed_pixels"] == 0
        mask = block.last_result.outputs["maps"]["valid"]
        y_rows, x_columns = np.nonzero(mask[:, 355:435])
        lost_pixel = int(x_columns[0] + 355), int(y_rows[0])
        with monkeypatch.context() as frozen:
            frozen.setattr(type(block), "create_plugin_dialog", _forbid)
            frozen.setattr(integration, "execute", _forbid)
            frozen.setattr(type(block.cache), "get", _forbid)
            assert inspector.plugin_review_button.isVisible()
            inspector.plugin_review_button.click()
            dialog = inspector._plugin_review_dialog
            assert dialog is not None and not dialog.isModal()
            baseline = dialog.snapshot
            assert baseline.frame_count == 8
            observations = baseline.observations(lost_pixel)
            original_codes = [row["test_code"] for row in observations]
            dialog.pin_button.click()
            assert not dialog.comparison.export_button.isEnabled()

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None)
        assert block.state == "fail", block.error
        assert block.last_result.outputs["count"] == 114_356
        assert block.last_result.outputs["changed_pixels"] == 114_356
        assert dialog.snapshot is baseline
        assert "frozen review stays unchanged" in dialog.status.text()
        with monkeypatch.context() as frozen:
            frozen.setattr(integration, "execute", _forbid)
            frozen.setattr(type(block.cache), "get", _forbid)
            dialog.capture_button.click()
            reordered = dialog.snapshot
            assert reordered.record.report["fail_reasons"] == ["configured_phase_change_exceeded"]
            observed = [row["test_code"] for row in reordered.observations(lost_pixel)]
            assert observed == [*original_codes[1:4], original_codes[0], *original_codes[4:]]
            pair = dialog.comparison.pair
            assert pair.counts["comparable in both"] == 114_356
            x, y = lost_pixel
            assert abs(pair.phase_delta[y, x, 0]) == pytest.approx(np.pi / 2)
            assert pair.phase_delta[y, x, 1] == pytest.approx(0)

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None)
        assert block.state == "fail", block.error
        assert dialog.snapshot is reordered
        with monkeypatch.context() as frozen:
            frozen.setattr(integration, "execute", _forbid)
            frozen.setattr(type(block.cache), "get", _forbid)
            dialog.capture_button.click()
            limited = dialog.snapshot
            report = limited.record.report
            assert report["fail_reasons"] == ["insufficient_comparable_coverage"]
            assert report["comparable_pixels"] == 86_860
            assert report["maximum_observed_change_rad"] == 0
            pair = dialog.comparison.pair
            assert pair.counts["lost coverage"] == 27_496
            assert pair.counts["gained coverage"] == 0
            assert pair.pixel(*lost_pixel) == ("lost coverage", [None, None])
            folder = pair.export(tmp_path / "coverage")
            np.testing.assert_array_equal(
                np.load(folder / "coverage.npy", allow_pickle=False), pair.coverage,
            )
            saved_report = json.loads((folder / "comparison.json").read_bytes())
            assert saved_report["baseline"]["recipe_sha256"] == pin
            assert saved_report["baseline"]["snapshot_id"] == baseline.provenance["snapshot_id"]
            assert saved_report["current"]["snapshot_id"] == limited.provenance["snapshot_id"]

        filmstrip = window.graph.filmstrip.snapshot()
        assert [row["state"] for row in filmstrip] == ["pass", "fail", "fail"]
        assert all(row["override"] is not None for row in filmstrip)
        tickets = window.graph.ticket_results.snapshot()["tickets"]
        assert [row["status"] for row in tickets] == ["final_pass", "final_fail", "final_fail"]
        assert target.read_bytes() == saved
        assert hashlib.sha256(recipe.read_bytes()).hexdigest() == pin
        assert not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible())
