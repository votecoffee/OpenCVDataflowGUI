"""Exercise the bundled Simple3DLocate Results action on saved point clouds."""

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

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/3d_locate"
PACKAGE = "opencv_simple_3d_locate"


def _wait_for(app, ready, message):
    deadline = time.monotonic() + 90
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(0.01)


def _forbid(*args, **kwargs):
    pytest.fail("Completed review tried to localize, reload a recipe, or open training")


def _assert_cloud(frozen, source):
    assert (frozen.units, frozen.frame, frozen.source_size) == (
        source.units, source.frame, source.source_size,
    )
    for key in ("points", "colors", "normals", "pixels"):
        preserved = getattr(frozen, key)
        original = getattr(source, key)
        if original is None:
            assert preserved is None
        else:
            np.testing.assert_array_equal(preserved, original)


def _assert_recorded_depth(review, snapshot, destination):
    assert review.samples_button.isEnabled()
    review.samples_button.click()
    view = review.sample_review
    samples = snapshot.depth_samples("accepted", 0)
    assert view is not None and samples is not None
    assert view.table.rowCount() == len(samples.model_rows) > 0
    assert np.any(samples.return_pixels[:, 0] >= 0)
    view.table.setCurrentCell(1, 0)
    target = view.export_to(destination)
    details = json.loads((target / "report.json").read_bytes())
    assert details["selected_row"] == 1 and details["selection"]["kind"] == "accepted"
    assert details["provenance"]["execution_count"] == snapshot.provenance["execution_count"]
    with np.load(target / "depth_samples.npz", allow_pickle=False) as archive:
        for key in ("projected_pixels", "return_pixels", "measured_z", "residual", "states"):
            np.testing.assert_array_equal(archive[key], getattr(samples, key))
    view.reject()


def _assert_export(review, target, snapshot, output, recipe):
    directory = review.export_to(target)
    receipt = json.loads((directory / "review.json").read_bytes())
    assert receipt["execution_binding"] == snapshot.record.identifier
    for key in (
        "inference_reexecuted", "verification_reexecuted", "recipe_reloaded", "training_changed",
    ):
        assert not receipt[key]
    assert (directory / "executed_recipe.s3l").read_bytes() == recipe
    for name in snapshot.input_cloud_names:
        np.testing.assert_array_equal(
            np.load(directory / f"{name}_points.npy", allow_pickle=False),
            snapshot.input_cloud(name).points,
        )
    np.testing.assert_array_equal(
        np.load(directory / "default_fit_points.npy", allow_pickle=False), output["fit"].points,
    )
    for index, pose in enumerate(output["poses"]):
        np.testing.assert_array_equal(
            np.load(directory / f"accepted_{index}_pose.npy", allow_pickle=False),
            pose["source_to_target"],
        )
    return receipt


@pytest.mark.local_examples
@pytest.mark.parametrize(("case", "count", "status"), [
    ("tless_match", 1, "located"),
    ("tless_no_match", 0, "verification_failed"),
    ("generated_surface", 2, "located"),
    ("dev/completed_runtime/empty_control", 0, "insufficient_scene_points"),
])
def test_bundled_3d_locate_completed_review(app, tmp_path, monkeypatch, case, count, status):
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    saved = tmp_path / "relocated.json"
    try:
        graph = Graph.load(EXAMPLES / case / "project.json", window.registry)
        try:
            if case == "tless_match":
                graph.blocks["locate"].parameters["retain_depth_samples"] = True
            graph.save(saved)
        finally:
            graph.close()
        original = saved.read_bytes()
        window.open_path(saved)
        locate = window.graph.blocks["locate"]
        params = copy.deepcopy(locate.parameters)
        module = importlib.import_module(type(locate).__module__)
        wheel_name, checksum = BUNDLES[PACKAGE]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(module.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == checksum
        recipe = (tmp_path / params["recipe_path"]).read_bytes()
        assert hashlib.sha256(recipe).hexdigest() == params["sha256"]

        window.show()
        window.scene.nodes[locate.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)
        app.processEvents()
        monkeypatch.setattr(type(locate), "create_plugin_dialog", _forbid)
        assert inspector.plugin_review_button.isVisible()
        inspector.plugin_review_button.click()
        review = inspector._plugin_review_dialog
        assert review is not None and not review.isModal()
        assert review.snapshot is None and not review.export_button.isEnabled()

        window.start_run(False)
        _wait_for(app, lambda: window.runner is None, "Simple3DLocate did not finish")
        assert locate.state == ("pass" if count else "fail"), locate.error
        assert inspector._plugin_review_dialog is review
        assert review.snapshot is None
        output = locate.last_result.outputs
        assert output["count"] == count
        assert (output["pose"] is not NO_VALUE) is bool(count)

        with monkeypatch.context() as guard:
            guard.setattr(module.Locator, "locate", _forbid)
            guard.setattr(module, "load_recipe", _forbid)
            review.capture_button.click()
            snapshot = review.snapshot
            assert snapshot is not None, review.status.text()
            assert snapshot.record.report == json.loads(json.dumps(output["report"]))
            assert snapshot.provenance["passed"] is bool(count)
            assert snapshot.recipe_bytes == recipe
            assert snapshot.selection()["status"] == status
            assert review.flyaround.isEnabled() is (status != "insufficient_scene_points")

            for name in snapshot.input_cloud_names:
                _assert_cloud(snapshot.input_cloud(name), locate.last_inputs[name])
                review.select_evidence("input", name)
                assert not review.layers["scene"].isEnabled()
                _assert_cloud(review.cloud, snapshot.input_cloud(name))

            if count:
                review.select_evidence("accepted", 0)
                pose = snapshot.selection("accepted", 0)["evidence"]["source_to_target"]
                np.testing.assert_array_equal(pose, output["pose"]["source_to_target"])
            elif status == "verification_failed":
                assert "depth_scene" in snapshot.input_cloud_names
                review.select_evidence("rejected", 0)
                assert snapshot.selection("rejected", 0)["status"] == "rejected_not_a_detection"
            if case == "tless_match":
                _assert_recorded_depth(review, snapshot, tmp_path / "depth-samples")
            receipt = _assert_export(review, tmp_path / "review", snapshot, output, recipe)
            assert receipt["completed_result"]["assessment"]["status"] == status
            if case == "generated_surface":
                review.pin_button.click()
                assert review.comparison_dialog.report["state"] == "same_completion"

        if case == "generated_surface":
            window.start_run(False)
            _wait_for(app, lambda: window.runner is None, "Generated replay did not finish")
            assert review.snapshot is snapshot
            assert "frozen" in review.status.text().lower()
            with monkeypatch.context() as guard:
                guard.setattr(module.Locator, "locate", _forbid)
                guard.setattr(module, "load_recipe", _forbid)
                review.capture_button.click()
                assert review.snapshot is not snapshot
                comparison = review.comparison_dialog
                for selector in comparison.selectors:
                    row = next(
                        row for row in range(selector.count())
                        if tuple(selector.itemData(row)) == ("accepted", 0)
                    )
                    selector.setCurrentIndex(row)
                comparison.focus.setChecked(True)
                path = comparison.export_to(tmp_path / "comparison")
                report = json.loads((path / "comparison.json").read_bytes())
                assert report["state"] == "compared"
                before, after = report["reference"], report["current"]
                assert before["execution_binding"] != after["execution_binding"]
                for selection in (before["selected"], after["selected"]):
                    assert selection["kind"] == "accepted" and selection["index"] == 0
                np.testing.assert_allclose(
                    before["selected"]["evidence"]["source_to_target"],
                    after["selected"]["evidence"]["source_to_target"],
                    atol=1e-8,
                )

        assert locate.parameters == params and saved.read_bytes() == original
        assert not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible(), "Editor did not close")
