"""Read-only classifier Results workflow with the public, frozen VegQual recipes."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from test_editor import pump_until

from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Graph
from opencv_dataflow.simple_classifier import dataflow
from opencv_dataflow.simple_classifier.model import Classifier, read_image

VEGQUAL = (
    Path(__file__).resolve().parents[1] / "examples/Simple Plugins/image_classification/vegqual"
)


def _fail_if_called(*args, **kwargs):
    pytest.fail("Completed classification review ran inference, model loading, or training")


def _assert_capture(snapshot, block, image_path, measure):
    report = snapshot.report()
    prediction = report["prediction"]
    assert len(prediction["probabilities"]) == 4
    for name in ("label", "score", "confusion", "probabilities"):
        assert prediction[name] == block.last_result.outputs[name]
    assert report["executed_parameters"] == block.parameters
    assert report["provenance"]["passed"] == block.last_result.passed
    assert report["score_limits"]["meets_limits"] == block.last_result.outputs["meets_score_limits"]
    evidence = report["score_evidence"]
    assert evidence["measure"] == measure
    weights = evidence["weights"]
    total = math.fsum(weights.values())
    assert total > 0
    for row in prediction["probabilities"]:
        assert row["score"] == pytest.approx(100 * weights[row["label"]] / total)
    payload = report["provenance"]["inputs"]["image"]
    assert payload["ticket"] == block.input_payloads["image"]["ticket"]
    assert payload["ticket"]["value"] == image_path.name
    assert payload["spatial"] == block.input_payloads["image"]["spatial"]
    np.testing.assert_array_equal(snapshot.source_pixels, read_image(image_path))
    assert not snapshot.source_pixels.flags.writeable

    manifest = block.project_dir / block.parameters["model"]
    model = manifest.with_name("surface.npz" if measure != "tree_votes" else "forest.yml")
    assert report["asset_sha256"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (manifest, model)
    }
    return report


@pytest.mark.parametrize(("filename", "measure"), [
    ("surface_texture_score_limits.json", "nearest_mean_standardized_l1"),
    ("color_and_layout_score_limits.json", "tree_votes"),
])
def test_bundled_classifier_results_replay_review_and_export(
    app, tmp_path, monkeypatch, filename, measure,
):
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    graph = Graph.load(VEGQUAL / filename, window.registry)
    project = tmp_path / filename
    try:
        graph.save(project)
    finally:
        graph.close()
    original_project = project.read_bytes()
    window.open_path(project)
    block = window.graph.blocks["classifier"]
    paths = window.graph.blocks["test_images"].parameters["paths"]
    original_parameters = dict(block.parameters)
    inspector = window.inspector
    window.show()
    window.scene.nodes[block.id].setSelected(True)
    inspector.tabs.setCurrentWidget(inspector.results_page)
    app.processEvents()
    try:
        monkeypatch.setattr(dataflow.ClassifyImage, "create_plugin_dialog", _fail_if_called)
        assert inspector.plugin_review_button.isVisible()
        inspector.plugin_review_button.click()
        review = inspector._plugin_review_dialog
        assert review is not None and not review.isModal()
        assert review.snapshot is None and not review.export_button.isEnabled()
        assert "completed" in review.status.text().casefold()

        first = None
        reports = []
        for index in range(2):
            window.start_run(False)
            pump_until(app, lambda: window.runner is None, seconds=30)
            assert block.state in ("pass", "fail"), block.error
            assert inspector._plugin_review_dialog is review
            if first is not None:
                assert review.snapshot is first and "frozen" in review.status.text()
                assert f"Ticket {Path(paths[0]).name}" in review.windowTitle()

            with monkeypatch.context() as guard:
                guard.setattr(dataflow, "load_classifier", _fail_if_called)
                guard.setattr(Classifier, "predict", _fail_if_called)
                guard.setattr(Classifier, "predict_with_evidence", _fail_if_called)
                review.capture_button.click()
            captured = review.snapshot
            assert captured is not None
            image_path = tmp_path / paths[index]
            reports.append(_assert_capture(captured, block, image_path, measure))
            assert f"Ticket {image_path.name}" in review.windowTitle()
            assert review.capture_table.item(index, 1).text() == image_path.name
            if index == 0:
                first = captured

        assert len(review.comparison) == 2
        assert reports[0]["source_image"]["sha256"] != reports[1]["source_image"]["sha256"]
        old = {row["label"]: row["score"] for row in reports[0]["prediction"]["probabilities"]}
        new = {row["label"]: row["score"] for row in reports[1]["prediction"]["probabilities"]}
        comparison = review.comparison.comparison(1)
        assert comparison["candidate_changes_pp"] == pytest.approx(
            {name: value - old[name] for name, value in new.items()}
        )

        draft = inspector.fields["minimum_winner_score_pct"]
        draft.setText("-1")
        review.tabs.setCurrentWidget(review.limit_page)
        review.minimum_score.setValue(50)
        review.maximum_confusion.setValue(75)
        assert [
            row["meets_limits"] for row in review.limit_preview["captures"]
        ] == [
            report["score_limits"]["meets_limits"] for report in reports
        ]
        assert review.limit_table.item(0, 1).text() == Path(paths[0]).name
        assert review.limit_table.item(1, 1).text() == Path(paths[1]).name
        review.minimum_score.setValue(100)
        review.maximum_confusion.setValue(0)
        assert all(not row["meets_limits"] for row in review.limit_preview["captures"])
        json_path = review.comparison.export_score_limits(tmp_path / "limits.json", 100, 0)
        preview = json.loads(json_path.read_bytes())
        assert preview == review.limit_preview
        assert [row["ticket"] for row in preview["captures"]] == [
            report["provenance"]["inputs"]["image"]["ticket"] for report in reports
        ]
        assert block.parameters == original_parameters
        assert draft.text() == "-1"
        assert project.read_bytes() == original_project

        review.capture_table.selectRow(0)
        assert review.snapshot is first
        assert f"Ticket {Path(paths[0]).name}" in review.windowTitle()
        with monkeypatch.context() as guard:
            guard.setattr(dataflow, "load_classifier", _fail_if_called)
            guard.setattr(Classifier, "predict", _fail_if_called)
            guard.setattr(Classifier, "predict_with_evidence", _fail_if_called)
            archive = review.export_to(tmp_path / "frozen")
        exported = json.loads((archive / "review.json").read_bytes())
        assert exported["prediction"] == reports[0]["prediction"]
        assert exported["provenance"] == reports[0]["provenance"]
        assert exported["asset_sha256"] == reports[0]["asset_sha256"]
        for name, expected in exported["asset_sha256"].items():
            content = (archive / "executed_recipe" / name).read_bytes()
            assert hashlib.sha256(content).hexdigest() == expected
        np.testing.assert_array_equal(
            np.load(archive / "consumed_input.npy", allow_pickle=False), first.source_pixels,
        )

        if measure != "tree_votes":
            window.profile_choice.setCurrentText("lean")
            window.start_run(False)
            pump_until(app, lambda: window.runner is None, seconds=30)
            review.capture_button.click()
            assert "Previous frozen frame remains displayed" in review.status.text()
            assert review.snapshot is first and review.export_button.isEnabled()
            assert len(review.comparison) == 2
        review.reject()
        app.processEvents()
        assert inspector._plugin_review_dialog is None
        assert not warnings
        assert block.parameters == original_parameters and project.read_bytes() == original_project
    finally:
        if window.runner is not None:
            window.stop_run()
            pump_until(app, lambda: window.runner is None, seconds=30)
        window.dirty = False
        window.close()
