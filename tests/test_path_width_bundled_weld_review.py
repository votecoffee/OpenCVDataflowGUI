"""Verify the bundled editor workflow on real welds and a published mask."""

import hashlib
import importlib
import json
import shutil
import time
from pathlib import Path

import pytest

from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Graph
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES

CASE = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/path_width/weld_bead"
PACKAGE = "opencv_simple_path_width"


def _wait_for(app, ready):
    deadline = time.monotonic() + 40
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail("The editor did not publish the expected result")
        time.sleep(0.01)


def _forbid(*args, **kwargs):
    pytest.fail("Completed review must use captured measurements")


@pytest.mark.local_examples
def test_bundled_real_weld_compares_widths_and_preserves_missing_pairs(
    app, monkeypatch, tmp_path,
):
    moved = tmp_path / "moved"
    shutil.copytree(CASE / "assets", moved / "assets")
    original = moved / "project.json"
    shutil.copyfile(CASE / "project.json", original)
    target = tmp_path / "review" / "project.json"
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    try:
        target.parent.mkdir()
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
        recipe = target.parent / block.parameters["recipe_path"]
        recipe_bytes = recipe.read_bytes()

        window.show()
        window.scene.nodes[block.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)
        window.start_run(False)
        _wait_for(app, lambda: window.runner is None)
        assert block.state == "pass", block.error

        with monkeypatch.context() as frozen:
            frozen.setattr(integration, "_read_pinned", _forbid)
            frozen.setattr(type(block._completed_review.recipe), "measure", _forbid)
            assert inspector.plugin_review_button.isVisible()
            inspector.plugin_review_button.click()
            review = inspector._plugin_review_dialog
            assert review is not None and not review.isModal()
            setup = review.snapshot
            assert setup.record.result.coverage == 1
            review.pin_button.click()
            comparison = review.comparison
            assert comparison.report["pairing_status"] == "same_completion"
            assert not comparison.export_button.isEnabled()

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None)
        assert block.state == "pass", block.error
        assert review.snapshot is setup
        assert "Frozen review stays unchanged" in review.status.text()
        review.capture_button.click()
        clear = review.snapshot
        assert clear.source_sha256 != setup.source_sha256
        assert comparison.report["pairing_status"] == "paired"
        assert all(row["width_change_px"] is not None for row in comparison.report["stations"])

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None)
        assert block.state == "fail", block.error
        assert review.snapshot is clear
        with monkeypatch.context() as frozen:
            frozen.setattr(integration, "_read_pinned", _forbid)
            frozen.setattr(type(block._completed_review.recipe), "measure", _forbid)
            review.capture_button.click()
            difficult = review.snapshot
            assert (
                difficult.provenance["execution_count"] == clear.provenance["execution_count"] + 1
            )
            assert difficult.record.result.coverage == pytest.approx(18 / 31)
            assert difficult.record.result.longest_gap_px == 24
            report = comparison.report
            assert report["pairing_status"] == "paired"
            assert not report["measurement_reexecuted"]
            assert report["reference"]["manifest_sha256"] == report["current"]["manifest_sha256"]
            missing = [row for row in report["stations"] if row["width_change_px"] is None]
            assert len(missing) == 13
            assert all(row["current"]["width_px"] is None for row in missing)
            assert all(row["status_changed"] for row in missing)
            exported = comparison.export_to(tmp_path / "comparison.json")
            assert json.loads(exported.read_bytes()) == report

            review.groups_button.click()
            assert any(group.category == "missing" for group in review.groups_review.groups)
            review.groups_review.reject()

            review.width_button.click()
            preview = review.width_preview
            preview.minimum.setText("0")
            preview.maximum.setText("200")
            preview.preview()
            assert preview.report["counts"]["unavailable"] == 13
            assert preview.report["counts"]["cleared"] == 2
            assert "coverage_below_minimum" in preview.report["executed_failures"]
            assert not preview.report["executed_passed"]
            preview.reject()

            review.mask_button.click()
            mask = review.mask_review
            annotation = moved / "assets/20231114_11h25m52s_B04_3_mask.png"
            mask.load_mask(str(annotation))
            _wait_for(app, lambda: mask.pending is None)
            assert mask.result is not None, mask.status.text()
            mask_report = mask.result.report
            assert mask_report["annotation_sha256"] == hashlib.sha256(
                annotation.read_bytes()
            ).hexdigest()
            assert mask_report["source_sha256"] == difficult.source_sha256
            assert mask_report["reference_width_without_measurement"] == 11
            assert mask_report["width_errors_px"]["paired"] == 16
            assert mask_report["width_errors_px"]["mean_absolute_error"] == pytest.approx(
                17.8, abs=0.1,
            )
            mask_export = mask.export_to(tmp_path / "mask-review")
            assert (mask_export / "annotation.png").read_bytes() == annotation.read_bytes()

        tickets = window.graph.ticket_results.snapshot()["tickets"]
        assert [row["status"] for row in tickets] == ["final_pass", "final_pass", "final_fail"]
        filmstrip = window.graph.filmstrip.snapshot()
        assert [(row["filename"], row["state"]) for row in filmstrip] == [
            ("20230930_21h03m42s_B11_1.png", "pass"),
            ("20231113_19h46m30s_B13_3.png", "pass"),
            ("20231114_11h25m52s_B04_3.png", "fail"),
        ]
        assert all(row["override"] is not None and row["thumbnail"] for row in filmstrip)
        assert target.read_bytes() == saved
        assert recipe.read_bytes() == recipe_bytes
        assert not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible())
