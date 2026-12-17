"""Exercise the bundled Simple3DMeasure Results action on saved measurements."""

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

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/3d_measure"
PACKAGE = "opencv_simple_3d_measure"


def _wait_for(app, ready, message):
    deadline = time.monotonic() + 60
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(0.01)


def _forbid(*args, **kwargs):
    pytest.fail("Reading completed measurements attempted to refit, reload, or train")


def _save_project(window, case, target):
    filename = "project.json" if case == "real13" else f"{case}.json"
    graph = Graph.load(EXAMPLES / "inspection" / filename, window.registry)
    try:
        graph.save(target)
        return {name: copy.deepcopy(block.parameters) for name, block in graph.blocks.items()}
    finally:
        graph.close()


def _assert_measurements(review, block, expected):
    assert block.state == ("pass" if expected["passed"] else "fail"), block.error
    output = block.last_result.outputs
    snapshot = review.snapshot
    assert snapshot.record.report == json.loads(json.dumps(output["report"]))
    assert snapshot.provenance["passed"] is expected["passed"]
    rows = output["measurements"]
    assert review.table.rowCount() == len(rows)
    archived = expected["outputs"]["measurements"]
    for index, (actual, prior) in enumerate(zip(rows, archived, strict=True)):
        for key in ("name", "kind", "units", "status", "lower", "upper"):
            assert actual[key] == prior[key]
        value = actual["value"]
        if prior["value"] is None:
            assert value is None and review.table.item(index, 2).text() == "Unavailable"
        else:
            assert value == pytest.approx(prior["value"], abs=1e-7)
            assert float(review.table.item(index, 2).text()) == value
        assert review.table.item(index, 6).text() == actual["status"]
    assert output["count"] == sum(row["value"] is not None for row in rows)
    assert (output["value"] is NO_VALUE) is (snapshot.measurement()["value"] is None)


def _assert_limit_preview(review, target, case):
    recorded = review.snapshot.measurement()
    review.limit_button.click()
    panel = review.limit_dialog
    assert panel is not None
    panel.lower.setText("10")
    panel.upper.setText("20")
    expected = "out_of_limits" if case == "good" else "unavailable"
    assert panel.report["preview"]["status"] == expected, panel.status.text()
    value = recorded["value"]
    assert panel.report["value"] == value
    assert panel.report["recorded"]["status"] == recorded["status"]
    receipt = json.loads((panel.export_to(target) / "limit_preview.json").read_bytes())
    assert receipt["execution_binding"] == review.snapshot.record.identifier
    assert receipt["preview"]["status"] == expected
    panel.reject()


def _assert_frozen_export(review, block, recipe, target, case):
    snapshot = review.snapshot
    source = block.last_inputs["scene"]
    review.mode.setCurrentIndex(review.mode.findData("input"))
    assert review.flyaround.isEnabled()
    assert (review.cloud.units, review.cloud.frame, review.cloud.source_size) == (
        source.units, source.frame, source.source_size,
    )
    np.testing.assert_array_equal(review.cloud.points, source.points)
    regions = snapshot.residual_report()["regions"]
    region = "top" if case in ("good", "raised", "missing") else next(iter(regions))
    review.region.setCurrentIndex(review.region.findData(region))
    review.mode.setCurrentIndex(review.mode.findData("residuals"))
    receipt = json.loads((review.export_to(target) / "review.json").read_bytes())
    assert receipt["execution_binding"] == snapshot.record.identifier
    assert receipt["selected_region"] == region
    assert (target / "executed_recipe.s3m").read_bytes() == recipe
    for field in (
        "measurement_reexecuted", "fit_reexecuted", "recipe_reloaded", "training_changed",
    ):
        assert not receipt[field]
    for member in ("points", "colors", "normals", "pixels"):
        value = getattr(source, member)
        if value is not None:
            np.testing.assert_array_equal(
                np.load(target / f"consumed_scene_{member}.npy", allow_pickle=False), value,
            )
    if "fixture" in block.last_inputs:
        fixture = block.last_inputs["fixture"]
        assert receipt["fixture_input"] == fixture
        np.testing.assert_allclose(
            np.load(target / "measurement_fixture.npy", allow_pickle=False),
            fixture["source_to_target"], rtol=0, atol=1e-8,
        )
    output = block.last_result.outputs
    if case == "graphics_off":
        assert receipt["emitted_clouds"] == []
        assert output["fit"] is output["residuals"] is NO_VALUE
        assert (target / "selected_display.ply").is_file()
    elif output["fit"] is not NO_VALUE:
        np.testing.assert_array_equal(
            np.load(target / "fit_points.npy", allow_pickle=False), output["fit"].points,
        )
    row = next(row for row in receipt["exported_regions"] if row["name"] == region)
    residual_file = target / f"{row['prefix']}_residual.npy"
    summary = receipt["residual_review"]["regions"][region]
    if row["available"]:
        residuals = np.load(residual_file, allow_pickle=False)
        histogram = summary["histogram"]
        assert len(residuals) == summary["residual_points"] == summary["selected_points"]
        assert sum(histogram["counts"]) + histogram["below_range"] + histogram["above_range"] == (
            len(residuals)
        )
        assert (target / "histogram.png").stat().st_size > 0
    else:
        assert summary["histogram"] is None and not residual_file.exists()


@pytest.mark.local_examples
@pytest.mark.parametrize("case", ("good", "raised", "missing", "line_guard", "flatness",
                                  "graphics_off", "real13"))
def test_bundled_3d_measure_completed_review(app, tmp_path, monkeypatch, case):
    expected = json.loads((EXAMPLES / "dev/completed_runtime/expected.json").read_bytes())
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    saved = tmp_path / "relocated.json"
    try:
        _save_project(window, case, saved)
        original = saved.read_bytes()
        window.open_path(saved)
        measure = window.graph.blocks["measure"]
        params = copy.deepcopy(measure.parameters)
        module = importlib.import_module(type(measure).__module__)
        wheel_name, checksum = BUNDLES[PACKAGE]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(module.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == checksum
        recipe = (tmp_path / params["recipe_path"]).read_bytes()
        assert hashlib.sha256(recipe).hexdigest() == params["sha256"]

        window.show()
        window.scene.nodes[measure.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)
        app.processEvents()
        monkeypatch.setattr(type(measure), "create_plugin_dialog", _forbid)
        inspector.plugin_review_button.click()
        review = inspector._plugin_review_dialog
        assert review is not None and not review.isModal()
        assert review.snapshot is None and not review.export_button.isEnabled()

        cases = (case, "real24") if case == "real13" else (case,)
        for index, current in enumerate(cases):
            previous = review.snapshot
            if index:
                # Advance the recorded source and its paired fixture in the same open graph.
                second = _save_project(window, current, tmp_path / "next.json")
                assert second["measure"] == params
                for name in ("scene", "fixture"):
                    window.graph.blocks[name].parameters = second[name]
            window.start_run(False)
            _wait_for(app, lambda: window.runner is None, "Simple3DMeasure did not finish")
            assert inspector._plugin_review_dialog is review and review.snapshot is previous
            with monkeypatch.context() as guard:
                guard.setattr(module.Measurer, "measure", _forbid)
                guard.setattr(module, "load_recipe", _forbid)
                review.capture_button.click()
                assert review.snapshot is not None and review.snapshot is not previous
                assert review.snapshot.recipe_bytes == recipe
                _assert_measurements(review, measure, expected[current])
                _assert_frozen_export(review, measure, recipe, tmp_path / current, current)
                if case in ("good", "missing"):
                    _assert_limit_preview(review, tmp_path / "limits", case)
                if case == "real13" and index == 0:
                    review.pin_button.click()
                    assert review.comparison_dialog.report["state"] == "same_completion"
                    review.trend_button.click()
                elif index:
                    comparison = review.comparison_dialog.export_to(tmp_path / "comparison")
                    paired = json.loads((comparison / "comparison.json").read_bytes())
                    assert paired["state"] == "paired"
                    before, after = paired["reference"], paired["current"]
                    assert before["source_points_sha256"] != after["source_points_sha256"]
                    assert before["measurement_to_scene"] != after["measurement_to_scene"]
                    delta = next(row for row in paired["measurements"] if row["name"] == "height")
                    assert delta["delta"] == pytest.approx(45.164933499695124 - 48.03452313676571)
                    trend = review.trend_dialog.export_to(tmp_path / "trend")
                    frames = json.loads((trend / "trend.json").read_bytes())["captures"]
                    assert [row["execution_binding"] for row in frames] == [
                        before["execution_binding"], after["execution_binding"],
                    ]

        assert measure.parameters == params and saved.read_bytes() == original
        assert not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible(), "Editor did not close")
