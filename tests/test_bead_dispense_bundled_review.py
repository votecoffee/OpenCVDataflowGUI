"""Replay saved, plan-only bead evidence through the bundled editor action."""

import copy
import hashlib
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog

from opencv_dataflow.app import MainWindow
from opencv_dataflow.cloud_io import read_cloud
from opencv_dataflow.core import Graph
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/bead_dispense"
PACKAGE = "opencv_simple_bead_dispense"


def _wait_for(app, ready, message):
    deadline = time.monotonic() + 30
    while not ready():
        app.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(0.01)


def _forbid(*args, **kwargs):
    pytest.fail("Review attempted to plan, recompute the bead layout, or open teaching")


def _write_json(path, report):
    path.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _receipt_pair(example, tmp_path, report, recorded_root):
    if recorded_root is not None:
        accepted, blocked = (recorded_root / name for name in ("checked_dogleg", "blocked_dogleg"))
        recipe = accepted / "recipe.json"
        assert recipe.read_bytes() == (blocked / "recipe.json").read_bytes()
        return recipe, accepted / "plan-receipt.json", blocked / "plan-receipt.json"

    # A generated dialog control using the nominal endpoints of one travel and one bead interval.
    # It exercises the receipt format without asserting any MoveIt or robot result.
    recipe = example / "recipe.json"
    layout = {k: v for k, v in report.items() if k not in ("executed_recipe", "surface_teaching")}
    common = dict(
        schema="simple_bead_moveit_preview_v1",
        fixture_scope="Generated dialog control; no planner was called",
        frame=report["frame"],
        recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
        layout_report=layout,
        robot_motion_requested=False,
        dispense_requested=False,
    )
    first_bead = next(segment for segment in report["segments"] if segment["dispense"])
    phases = []
    intervals = []
    for index, (name, segment) in enumerate((
        ("approach", report["segments"][0]), ("bead_01", first_bead),
    )):
        top = [
            np.asarray(segment[f"frame_from_tcp_{key}"])[:3, 3].tolist()
            for key in ("start", "end")
        ]
        phases.append(dict(
            name=name, status="preview", fraction=1.0, duration_s=1.0,
            dispense=segment["dispense"], sampled_states=2, tcp_path_m=top,
        ))
        intervals.append(dict(
            phase=name, start_s=float(index), end_s=float(index + 1), dispense=segment["dispense"],
            mean_speed_m_s=segment["distance_m"],
            mean_flow_ml_s=segment["nominal_volume_ml"],
        ))
    accepted = _write_json(tmp_path / "checked-control.json", dict(
        common, passed=True, phases=phases,
        timeline=dict(
            schema="simple_bead_sampled_flow_v1", planned_duration_s=2.0,
            nominal_volume_ml=first_bead["nominal_volume_ml"],
            peak_interval_mean_flow_ml_s=first_bead["nominal_volume_ml"],
            sampled_bead_length_m=first_bead["distance_m"], bead_stop_times_s=[2.0],
            intervals=intervals,
        ),
    ))
    blocked = _write_json(tmp_path / "blocked-control.json", dict(
        common, passed=False, error="Generated partial-line control",
        phases=[phases[0], dict(
            name="bead_01", status="rejected", fraction=.4,
            requested_line_m=phases[1]["tcp_path_m"],
        )],
    ))
    return recipe, accepted, blocked


def _open_plan(monkeypatch, dialog, recipe, receipt):
    answers = iter((receipt, recipe))
    with monkeypatch.context() as scoped:
        scoped.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(answers)), ""))
        dialog.open_button.click()


def _assert_export(dialog, directory, recipe, receipt, *, accepted):
    target = dialog.export_to(directory)
    assert (target / "recipe.json").read_bytes() == recipe.read_bytes()
    assert (target / "plan-receipt.json").read_bytes() == receipt.read_bytes()
    assert (target / "flow-timeline.png").is_file() is accepted
    exported = read_cloud(target / "motion-preview.ply")
    expected = dialog.full_cloud
    assert (exported.units, exported.frame) == ("m", expected.frame)
    np.testing.assert_array_equal(exported.points, expected.points)
    np.testing.assert_array_equal(exported.colors, expected.colors)


@pytest.mark.local_examples
@pytest.mark.parametrize(("case", "length", "volume"), [
    ("level_dogleg", .29, 1.16),
    ("inclined_perimeter", .66, 2.112),
    ("recorded_dogleg", .29, 1.16),
])
def test_bundled_bead_saved_plan_review(app, tmp_path, monkeypatch, case, length, volume):
    recorded_root = None
    if case == "recorded_dogleg":
        path = os.environ.get("OPENCV_DATAFLOW_BEAD_REVIEW_RECORDS")
        if not path:
            pytest.skip("Set OPENCV_DATAFLOW_BEAD_REVIEW_RECORDS to the simulation receipts")
        recorded_root = Path(path)
    example = EXAMPLES / ("level_dogleg" if recorded_root is not None else case)
    window = MainWindow(
        recovery_directory=tmp_path / "recovery", library_directory=tmp_path / "library",
    )
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    saved = tmp_path / "relocated.json"
    try:
        graph = Graph.load(example / "project.json", window.registry)
        try:
            graph.save(saved)
        finally:
            graph.close()
        original = saved.read_bytes()
        window.open_path(saved)
        bead = window.graph.blocks["bead"]
        params = copy.deepcopy(bead.parameters)
        module = importlib.import_module(type(bead).__module__)
        wheel_name, checksum = BUNDLES[PACKAGE]
        wheel = BUNDLE_DIRECTORY / wheel_name
        assert Path(module.__file__).is_relative_to(wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == checksum

        window.show()
        window.scene.nodes[bead.id].setSelected(True)
        inspector = window.inspector
        inspector.tabs.setCurrentWidget(inspector.results_page)
        app.processEvents()
        window.start_run(False)
        _wait_for(app, lambda: window.runner is None, "Bead plan preview did not finish")
        assert bead.state == "pass", bead.error
        report = bead.last_result.outputs["report"]
        frozen = json.loads(json.dumps(report))
        assert report["length_m"] == pytest.approx(length)
        assert report["nominal_volume_ml"] == pytest.approx(volume)
        assert not report["motion_checked"] and not report["motion_executed"]
        recipe, accepted, blocked = _receipt_pair(example, tmp_path, frozen, recorded_root)

        review_code = importlib.import_module(PACKAGE + ".workcell_review")
        monkeypatch.setattr(type(bead), "create_plugin_dialog", _forbid)
        monkeypatch.setattr(type(bead), "process", _forbid)
        monkeypatch.setattr(module, "preview", _forbid)
        monkeypatch.setattr(review_code, "preview", _forbid)
        assert inspector.plugin_review_button.isVisible()
        inspector.plugin_review_button.click()
        dialog = inspector._plugin_review_dialog
        assert dialog is not None and not dialog.isModal()
        assert json.loads(json.dumps(dialog.report)) == frozen
        assert dialog.review is None and not dialog.export_button.isEnabled()

        _open_plan(monkeypatch, dialog, recipe, accepted)
        checked = dialog.review
        assert checked is not None and checked.receipt["passed"], dialog.status.text()
        assert dialog.tabs.isTabEnabled(dialog.flow_tab)
        assert not dialog.timeline.image_item.pixmap().isNull()
        assert dialog.viewer.flyaround.isEnabled()
        assert dialog.phases.rowCount() == len(checked.receipt["phases"])
        if recorded_root is not None:
            assert checked.receipt["timeline"]["planned_duration_s"] == pytest.approx(19.245161974)
        dialog.phases.setCurrentCell(0, 0)
        assert dialog.phases.item(0, 0).text() == checked.receipt["phases"][0]["name"]
        assert len(dialog.viewer.cloud.points) < len(dialog.full_cloud.points)
        dialog.overview_button.click()
        assert dialog.viewer.cloud is dialog.full_cloud
        _assert_export(dialog, tmp_path / "checked-review", recipe, accepted, accepted=True)

        edited = tmp_path / "reformatted-recipe.json"
        edited.write_bytes(recipe.read_bytes() + b"\n")
        _open_plan(monkeypatch, dialog, edited, accepted)
        assert "matching recipe file" in dialog.status.text()
        assert dialog.review is checked and dialog.tabs.isTabEnabled(dialog.flow_tab)
        altered = dict(checked.receipt, robot_motion_requested=True)
        rejected = _write_json(tmp_path / "motion-requested.json", altered)
        _open_plan(monkeypatch, dialog, recipe, rejected)
        assert "plan-only outcome" in dialog.status.text()
        assert dialog.review is checked

        _open_plan(monkeypatch, dialog, recipe, blocked)
        assert dialog.review is not checked and not dialog.review.receipt["passed"]
        assert not dialog.tabs.isTabEnabled(dialog.flow_tab)
        assert dialog.timeline.image_item.pixmap().isNull()
        assert "No flow schedule" in dialog.summary.text()
        row = next(i for i, phase in enumerate(dialog.review.receipt["phases"])
                   if phase["status"] == "rejected")
        dialog.phases.setCurrentCell(row, 0)
        assert dialog.phases.item(row, 2).text() == "40.0%"
        colors = dialog.viewer.cloud.colors
        assert np.any(np.all(colors == review_code.LEGEND["rejected"], axis=1))
        assert not np.any(np.all(colors == review_code.LEGEND["nozzle"], axis=1))
        _assert_export(dialog, tmp_path / "blocked-review", recipe, blocked, accepted=False)

        assert bead.state == "pass" and bead.parameters == params
        assert json.loads(json.dumps(bead.last_result.outputs["report"])) == frozen
        assert saved.read_bytes() == original and not warnings
    finally:
        window.dirty = False
        window.close()
        _wait_for(app, lambda: not window.isVisible(), "Editor did not close")
