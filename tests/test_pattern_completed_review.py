"""Replay public examples through the pinned PatternMatch Results action."""

import copy
import hashlib
import importlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Graph
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES

PATTERNS = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/pattern_matching"
PACKAGE = "opencv_geometric_pattern_match"


def _fail_if_called(*args, **kwargs):
    pytest.fail("Read-only PatternMatch review loaded a recipe, searched, or opened training")


def _wait_for_run(app, window):
    deadline = time.monotonic() + 90
    while window.runner is not None:
        app.processEvents()
        assert time.monotonic() < deadline, "PatternMatch graph did not finish within 90 seconds"
        # Give the Python matcher thread CPU time while pumping Qt on the main thread.
        time.sleep(0.01)


def _assert_snapshot(snapshot, matcher, image_path, decode_mode, expected_count):
    output = matcher.last_result.outputs
    assert output["count"] == len(snapshot.record.matches) == expected_count
    assert len(snapshot.record.rejected) == len(output["review"]["rejected"])
    assert snapshot.record.model.sha256 == output["review"]["recipe_sha256"]
    assert snapshot.record.model.model_id == output["matches"]["pattern_id"]
    provenance = snapshot.provenance
    source_ticket = provenance["inputs"]["image"]["ticket"]
    assert source_ticket == matcher.input_payloads["image"]["ticket"]
    assert source_ticket["value"] == image_path.name
    assert provenance["passed"] is bool(expected_count)
    expected_pixels = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), decode_mode)
    np.testing.assert_array_equal(snapshot.source_pixels, expected_pixels)
    assert not snapshot.source_pixels.flags.writeable

    mapping = np.asarray(output["review"]["working_to_input"])
    for fit, record in zip(snapshot.record.matches, output["matches"]["items"], strict=True):
        xy = np.asarray(record["pose"]["source_to_target"])[:2, 2]
        predicted_xy = mapping @ [fit.pose.x, fit.pose.y, 1.0]
        np.testing.assert_allclose(xy, predicted_xy[:2], atol=1e-8)
        assert fit.score == pytest.approx(record["score"])
        if fit.parallax_coordinates is not None:
            assert record["parallax_coordinates"] == list(fit.parallax_coordinates)


@pytest.mark.parametrize(("project", "matcher_id", "counts", "decode_mode"), [
    ("visa_pcb2/project.json", "matcher", (1, 1), cv2.IMREAD_COLOR),
    ("asymmetric_brackets/wired_recipe.json", "matcher", (6, 4), cv2.IMREAD_GRAYSCALE),
    (
        "layered_part_views/parallax_project.json", "presentations", (6, 0),
        cv2.IMREAD_GRAYSCALE,
    ),
])
def test_pinned_patternmatch_completed_review(
    app, tmp_path, monkeypatch, project, matcher_id, counts, decode_mode,
):
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    filename, digest = BUNDLES[PACKAGE]
    wheel = BUNDLE_DIRECTORY / filename
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == digest
    source = PATTERNS / project
    graph = Graph.load(source, window.registry)
    destination = tmp_path / "reopened.json"
    try:
        graph.save(destination)
    finally:
        graph.close()
    saved = destination.read_bytes()
    window.open_path(destination)
    matcher = window.graph.blocks[matcher_id]
    params = copy.deepcopy(matcher.parameters)
    module = importlib.import_module(type(matcher).__module__)
    assert Path(module.__file__).is_relative_to(wheel)
    paths = window.graph.blocks["scene"].parameters["paths"]
    assert len(paths) == len(counts)
    recipe_owner = matcher if "recipe_path" in params else window.graph.blocks["recipe"]
    recipe = tmp_path / recipe_owner.parameters["recipe_path"]
    recipe_digest = recipe_owner.parameters["recipe_sha256"]
    assert hashlib.sha256(recipe.read_bytes()).hexdigest() == recipe_digest

    window.show()
    window.scene.nodes[matcher.id].setSelected(True)
    inspector = window.inspector
    inspector.tabs.setCurrentWidget(inspector.results_page)
    app.processEvents()
    try:
        monkeypatch.setattr(type(matcher), "create_plugin_dialog", _fail_if_called, raising=False)
        assert inspector.plugin_review_button.isVisible()
        inspector.plugin_review_button.click()
        review = inspector._plugin_review_dialog
        assert review is not None and not review.isModal()
        assert review.snapshot is None and not review.export_button.isEnabled()

        reference = None
        for index, accepted_count in enumerate(counts):
            window.start_run(False)
            _wait_for_run(app, window)
            assert matcher.state == ("pass" if accepted_count else "fail"), matcher.error
            assert inspector._plugin_review_dialog is review
            if reference is not None:
                assert review.snapshot is reference and "frozen" in review.status.text()
                assert review.comparison_dialog.captures == (reference, reference)

            with monkeypatch.context() as guard:
                for name in ("locate_all", "review_search", "load_recipe", "_pinned_archive"):
                    guard.setattr(module, name, _fail_if_called)
                review.capture_button.click()
                current = review.snapshot
                assert current is not None
                _assert_snapshot(
                    current, matcher, tmp_path / paths[index], decode_mode, accepted_count,
                )
                assert current.record.model.sha256 == recipe_digest
                if index == 0:
                    reference = current
                    review.table.selectRow(0)
                    review.focus_button.click()
                    assert review.selected() is current.record.matches[0]
                    review.pin_button.click()
                    assert review.comparison_dialog.report["state"] == "same_completion"
                else:
                    comparison = review.comparison_dialog
                    assert comparison.captures == (reference, current)
                    comparison.selectors[0].setCurrentIndex(1)
                    if accepted_count:
                        comparison.selectors[1].setCurrentIndex(1)
                    else:
                        output = matcher.last_result.outputs
                        assert output["pose"] == {} and output["matches"]["items"] == []
                        review.kind.setCurrentIndex(0)
                        assert review.table.rowCount() == 0
                    report = comparison.report
                    assert report["state"] == "comparable"
                    assert report["reference"]["capture"]["source_image"]["sha256"] != (
                        report["current"]["capture"]["source_image"]["sha256"]
                    )
                    if accepted_count:
                        assert any(row["delta_status"] == "recorded_difference"
                                   for row in report["metrics"])
                    else:
                        assert report["current"]["selected"] is None
                        assert all(row["delta"] is None for row in report["metrics"])
                    exported = comparison.export_to(tmp_path / "comparison")
                    summary = json.loads((exported / "comparison.json").read_bytes())
                    for side, frame_index in (("reference", 0), ("current", 1)):
                        provenance = summary[side]["capture"]["provenance"]
                        assert provenance["inputs"]["image"]["ticket"]["value"] == (
                            Path(paths[frame_index]).name
                        )
                export = review.export_to(tmp_path / f"review-{index}")
                receipt = json.loads((export / "review.json").read_bytes())["completed_execution"]
                assert receipt["execution_binding"] == current.record.identifier
                assert not receipt["search_reexecuted"] and not receipt["recipe_reloaded"]
                np.testing.assert_array_equal(
                    np.load(export / "consumed_input.npy", allow_pickle=False),
                    current.source_pixels,
                )

        if matcher_id == "presentations":
            assert all(fit.parallax_coordinates is not None for fit in reference.record.matches)
        review.reject()
        app.processEvents()
        assert inspector._plugin_review_dialog is None
        assert matcher.parameters == params and destination.read_bytes() == saved
        assert not warnings
    finally:
        if window.runner is not None:
            window.stop_run()
            _wait_for_run(app, window)
        window.dirty = False
        window.close()
