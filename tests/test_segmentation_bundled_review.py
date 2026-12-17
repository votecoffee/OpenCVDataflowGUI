"""Qualify the bundled segmentation Results action on the public replay projects."""

import copy
import hashlib
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/pixel_segmentation"
CONTROLS = "dev/completed_runtime"
PACKAGE = "opencv_defect_segmentation"


def _wait_for(app, ready, message):
    deadline = time.monotonic() + 60
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(0.01)


def _forbid(*args, **kwargs):
    pytest.fail("Review attempted segmentation, model/region loading, or training")


def _assert_capture(snapshot, segment, source, ticket, inspected, foreground, scores):
    output = segment.last_result.outputs
    assert snapshot.provenance["inputs"]["image"]["ticket"]["value"] == ticket
    assert snapshot.record.report == json.loads(json.dumps(output["report"]))
    assert snapshot.provenance["passed"] is bool(inspected)
    assert not snapshot.source_pixels.flags.writeable
    np.testing.assert_array_equal(snapshot.source_pixels, source)
    np.testing.assert_array_equal(snapshot.mask, output["mask"])
    np.testing.assert_array_equal(snapshot.inspected, output["inspected"])
    report = snapshot.report()
    assert report["source_inspected_pixels"] == inspected
    assert report["source_foreground_pixels"] == foreground
    assert report["score_source"] == scores
    assert report["state"] == ("measured" if inspected else "no_observed_pixels")
    assert report["source_foreground_fraction"] == (foreground / inspected if inspected else None)
    if scores == "output":
        np.testing.assert_array_equal(snapshot.scores, output["score_map"])
    else:
        assert output["score_map"] is NO_VALUE
        assert (snapshot.scores is None) is (scores == "not_retained")


def _assert_cutoff_preview(app, review, snapshot, original_foreground, target):
    review.cutoff_button.click()
    preview = review.cutoff_dialog
    assert preview is not None and preview.run_button.isEnabled()
    preview.area.setText(str(snapshot.mask.size + 1))
    preview.run_button.click()
    _wait_for(app, lambda: preview.pending is None, "Cutoff preview did not finish")
    assert preview.result is not None, preview.status.text()
    assert preview.result.report["source"]["removed"] == original_foreground
    assert not preview.result.mask.any()
    receipt = json.loads((preview.export_to(target) / "preview.json").read_bytes())
    assert receipt["completion"]["snapshot_id"] == snapshot.provenance["snapshot_id"]
    assert receipt["source"]["preview_foreground"] == 0
    assert review.snapshot is snapshot
    assert np.count_nonzero(snapshot.mask) == original_foreground
    preview.reject()


@pytest.mark.local_examples
@pytest.mark.parametrize(("case", "inspected", "foreground_counts", "scores"), [
    ("armbench_tote", 183848, (97845, 0), "output"),
    ("pcb_laminate", 321750, (65536, 70131), "output"),
    (f"{CONTROLS}/votes_unavailable", 321750, (65536,), "not_retained"),
    (f"{CONTROLS}/heatmap_only", 183848, (97845, 0), "heatmap"),
    (f"{CONTROLS}/unobserved", 0, (0,), "output"),
])
def test_bundled_completed_segmentation_review(
    app, tmp_path, monkeypatch, case, inspected, foreground_counts, scores,
):
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    saved = tmp_path / "relocated.json"
    try:
        graph = Graph.load(EXAMPLES / case / "project.json", window.registry)
        try:
            if case == "armbench_tote":
                graph.blocks["segment"].parameters["retain_patch_evidence"] = True
            graph.save(saved)
        finally:
            graph.close()
        original = saved.read_bytes()
        window.open_path(saved)
        segment = window.graph.blocks["segment"]
        params = copy.deepcopy(segment.parameters)
        module = importlib.import_module(type(segment).__module__)
        wheel_name, checksum = BUNDLES[PACKAGE]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(module.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == checksum
        assets = {
            "executed_model.yml": (tmp_path / params["model_path"]).read_bytes(),
        }
        if params["region_path"]:
            assets["executed_region.png"] = (tmp_path / params["region_path"]).read_bytes()

        image_link, = [
            link for link in window.graph.connections
            if link.target == segment.id and link.input == "image"
        ]
        window.show()
        window.scene.nodes[segment.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)
        app.processEvents()
        monkeypatch.setattr(type(segment), "create_plugin_dialog", _forbid)
        assert inspector.plugin_review_button.isVisible()
        inspector.plugin_review_button.click()
        review = inspector._plugin_review_dialog
        assert review is not None and not review.isModal()
        assert review.snapshot is None and not review.export_button.isEnabled()

        previous = None
        for index, foreground in enumerate(foreground_counts):
            window.start_run(False)
            _wait_for(app, lambda: window.runner is None, "Segmentation did not complete Run once")
            assert segment.state == ("pass" if inspected else "fail"), segment.error
            assert inspector._plugin_review_dialog is review and review.snapshot is previous
            source = window.graph.blocks[image_link.source].last_result.outputs[image_link.output]
            ticket = Path(window.graph.blocks["source"].parameters["paths"][index]).name
            with monkeypatch.context() as guard:
                guard.setattr(type(segment), "_verified_assets", _forbid)
                guard.setattr(type(segment), "_inspect", _forbid)
                guard.setattr(module.PixelSegmenter, "_from_yaml", _forbid)
                guard.setattr(module.PixelSegmenter, "_vote_scores", _forbid)
                review.capture_button.click()
                current = review.snapshot
                assert current is not None and current is not previous, review.status.text()
                _assert_capture(current, segment, source, ticket, inspected, foreground, scores)
                review.part.setCurrentIndex(1)
                if foreground:
                    assert review.table.rowCount() > 0
                    review.table.selectRow(0)
                    review.focus_button.click()
                else:
                    assert review.table.rowCount() == 0

                if not inspected:
                    review.probe(0, 0)
                    assert current.probe(0, 0)["decision"] == "unobserved"
                    assert current.probe(0, 0)["foreground"] is None
                if case == "armbench_tote" and index == 0:
                    assert current.sampled_region(0, 0) is not None
                    _assert_cutoff_preview(app, review, current, foreground, tmp_path / "cutoff")
                if len(foreground_counts) == 2 and index == 0:
                    review.pin_button.click()
                    assert review.comparison_dialog.report["state"] == "same_completion"
                elif index == 1:
                    comparison = review.comparison_dialog
                    assert comparison.captures[0] is previous
                    assert comparison.captures[1] is current
                    exported = comparison.export_to(tmp_path / "comparison")
                    comparison_report = json.loads((exported / "comparison.json").read_bytes())
                    assert comparison_report["state"] == "compared"
                    assert comparison_report["source_foreground_change_percentage_points"] == (
                        pytest.approx((foreground - foreground_counts[0]) * 100 / inspected)
                    )

                exported = review.export_to(tmp_path / f"review-{index}")
                receipt = json.loads((exported / "review.json").read_bytes())
                assert receipt["execution_binding"] == current.record.identifier
                for field in ("inference_reexecuted", "recipe_reloaded", "training_changed"):
                    assert not receipt[field]
                np.testing.assert_array_equal(
                    np.load(exported / "consumed_input.npy", allow_pickle=False), source,
                )
                assert (exported / "score_map.npy").is_file() is (scores != "not_retained")
                for name, expected in assets.items():
                    assert (exported / name).read_bytes() == expected
                previous = current

        assert segment.parameters == params and saved.read_bytes() == original
        assert not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible(), "Editor did not close")
