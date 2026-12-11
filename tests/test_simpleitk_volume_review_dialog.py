"""Offscreen interaction checks for linked navigation of a completed MRI snapshot."""

from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from test_editor import pump_until

from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Graph
from opencv_dataflow.plugin_dialog import PluginDialogContext

pytest.importorskip("SimpleITK")


PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/SimpleITK Tools/plane_review/hippocampus_001.json"
)


def test_completed_volume_view_links_scroll_click_and_overlay(app, monkeypatch, tmp_path):
    window = MainWindow()
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    try:
        copy = tmp_path / PROJECT.name
        source = Graph.load(PROJECT, window.registry)
        try:
            source.save(copy)
        finally:
            source.close()
        graph = Graph.load(copy, window.registry)
        window.replace_graph(graph)
        graph.set_run_profile("debug")
        graph.run()
        block = graph.blocks["oblique"]
        window.inspector.select(block)
        assert "linked volume slices" in window.inspector.plugin_review_button.text()
        window.inspector.open_plugin_review_dialog()
        dialog = window.inspector._plugin_review_dialog
        assert not warnings
        assert dialog is not None and dialog.isVisible() and not dialog.isModal()
        assert "Ticket hippocampus_001" in dialog.windowTitle()
        assert dialog.voxel_index == (18, 37, 11)
        assert set(dialog.views) == {"xy", "xz", "yz", "oblique"}
        assert all(view.image is not None and view.plane for view in dialog.views.values())
        xy, xz, yz = (dialog.views[k] for k in ("xy", "xz", "yz"))
        xy_key, xz_key, yz_key = (view.image.cacheKey() for view in (xy, xz, yz))
        counts = {node.id: node.timing.count for node in graph.processing_blocks()}
        parameters = dict(block.parameters)
        initial_crosshair = xz.crosshair
        event = QWheelEvent(
            QPointF(10, 10),
            QPointF(10, 10),
            QPoint(),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        app.sendEvent(xy, event)
        pump_until(app, lambda: xy.image.cacheKey() != xy_key)
        assert dialog.voxel_index == (18, 37, 12)
        assert xz.image.cacheKey() == xz_key and yz.image.cacheKey() == yz_key
        assert xz.crosshair[1] == pytest.approx(initial_crosshair[1] + 1)

        point = xy.image_rect().center().toPoint()
        QTest.mouseClick(xy, Qt.MouseButton.LeftButton, pos=point)
        pump_until(app, lambda: xz.image.cacheKey() != xz_key and yz.image.cacheKey() != yz_key)
        assert dialog.voxel_index == (17, 25, 12)
        assert "Physical XYZ  -18, -26, 13" == dialog.location.text()
        angle = dialog.views["oblique"]
        assert angle.plane["center_xyz"] == [-18, -26, 13]
        angle_key = angle.image.cacheKey()
        angle.stepped.emit(1)
        pump_until(app, lambda: angle.image.cacheKey() != angle_key)
        assert dialog.voxel_index == (17, 24, 13)
        assert angle.plane["center_xyz"] == [-18, -25, 14]
        overlay_key = xz.image.cacheKey()
        dialog.overlay.setChecked(False)
        pump_until(app, lambda: xz.image.cacheKey() != overlay_key)
        image = xz.image.toImage()
        assert all(
            image.pixelColor(x, 10).red() == image.pixelColor(x, 10).blue()
            for x in range(image.width())
        )
        QTest.mouseClick(dialog.reset_position_button, Qt.MouseButton.LeftButton)
        pump_until(app, lambda: angle.plane["center_xyz"] == [-19, -38, 12])
        assert dialog.voxel_index == (18, 37, 11)
        assert dialog.location.text() == "Physical XYZ  -19, -38, 12"
        assert not dialog.overlay.isChecked()
        assert dialog._display["window"] == [10, 110]
        assert block.parameters == parameters
        assert {node.id: node.timing.count for node in graph.processing_blocks()} == counts
        dialog.reject()
        assert window.inspector._plugin_review_dialog is None
    finally:
        window.dirty = False
        window.close()
        app.processEvents()


def test_linked_review_requires_completed_debug_inputs_and_valid_window(app):
    window = MainWindow()
    try:
        graph = Graph.load(PROJECT, window.registry)
        window.replace_graph(graph)
        block = graph.blocks["xy"]
        context = PluginDialogContext(graph, block)
        with pytest.raises(ValueError, match="No completed"):
            block.create_plugin_review_dialog(window, context)
        graph.set_run_profile("balanced")
        graph.run()
        with pytest.raises(ValueError, match="Run again in Debug"):
            block.create_plugin_review_dialog(window, context)

        graph.set_run_profile("debug")
        graph.run()
        dialog = block.create_plugin_review_dialog(window, context)
        try:
            assert set(dialog.views) == {"xy", "xz", "yz"}
            actual_window = dialog._display["window"]
            dialog.bounds[0].setText("1000")
            dialog.bounds[0].editingFinished.emit()
            assert "Lower below Upper" in dialog.warning.text()
            assert dialog._display["window"] == actual_window
            dialog.bounds[0].setText("0")
            dialog.bounds[1].setText("120")
            dialog.bounds[1].editingFinished.emit()
            assert dialog._display["window"] == [0, 120]
            assert dialog.warning.isHidden()
        finally:
            dialog.close()
            context._close()
    finally:
        window.dirty = False
        window.close()
        app.processEvents()
