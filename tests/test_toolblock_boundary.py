"""The nested canvas reflects the saved ToolBlock interface."""

import copy

from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog

from opencv_dataflow.app import MainWindow
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.canvas import CanvasScene
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblock_editor import InterfaceDialog
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock


def threshold_tool(registry):
    graph = Graph()
    threshold = graph.add(registry.create("cv.threshold", block_id="threshold"))
    tool = ToolBlock(
        graph,
        {"pixels": Binding(threshold.id, "image"), "override": Binding(threshold.id, "value")},
        {"mask": Binding(threshold.id, "image")},
        parameter_bindings={"cutoff": ParameterBinding(threshold.id, "value")},
        parameter_inputs=("cutoff",),
    )
    return tool, threshold


def test_boundary_panels_show_saved_targets_without_adding_blocks(app):
    tool, threshold = threshold_tool(builtin_registry())
    saved = copy.deepcopy(tool.definition())
    scene = CanvasScene(tool.graph)
    assert not scene.boundary_panels
    scene.toolblock_owner = tool
    scene.rebuild()
    assert tool.definition() == saved and list(scene.nodes) == ["threshold"]
    assert len(scene.presentation_nodes()) == 4
    inputs = scene.boundary_panels["inputs"]
    pixels, override = inputs.entries
    assert pixels.socket is scene.nodes[threshold.id].sockets[False, "image"]
    assert override.node is pixels.node and override.socket is None
    assert "Threshold.value" in inputs.tip_at(inputs.anchor(1))
    assert scene.boundary_panels["parameters"].entries[0].label == "cutoff · wired"
    links = {link.entry.name: link for link in scene.boundary_links}
    assert set(links) == {"pixels", "override", "mask", "cutoff"}
    assert links["pixels"].path().currentPosition() == pixels.socket.scenePos()
    assert links["mask"].path().currentPosition() == (
        scene.boundary_panels["outputs"].mapToScene(scene.boundary_panels["outputs"].anchor(0))
    )
    position = pixels.socket.scenePos()
    scene.nodes["threshold"].setPos(250, 80)
    assert pixels.socket.scenePos() != position
    assert links["pixels"].path().currentPosition() == pixels.socket.scenePos()
    assert inputs.sceneBoundingRect().right() < pixels.node.sceneBoundingRect().left()

    tool.input_bindings["override"] = Binding(threshold.id, "invalid")
    scene.rebuild()
    entry = scene.boundary_panels["inputs"].entries[1]
    assert entry.node is None and "target missing" in entry.tooltip
    assert "override" not in {link.entry.name for link in scene.boundary_links}
    parent = Graph()
    parent.add(tool)
    dialog = InterfaceDialog(tool, parent)
    dialog.focus_terminal("inputs", "override")
    choices = dialog.table.cellWidget(dialog.table.currentRow(), 3)
    assert choices.currentData() is None and choices.count() > 1
    dialog.close()
    parent.close()


def test_canvas_cannot_break_a_public_binding_with_an_internal_wire_or_delete(app):
    registry = builtin_registry()
    tool, threshold = threshold_tool(registry)
    source = tool.graph.add(registry.create("cv.threshold"))
    scene = CanvasScene(tool.graph)
    scene.toolblock_owner = tool
    scene.rebuild()
    warnings = []
    scene.warning.connect(warnings.append)

    scene.start_wire(scene.nodes[source.id].sockets[True, "image"])
    scene.finish_wire(scene.nodes[threshold.id].sockets[False, "image"])
    assert not tool.graph.connections and "public input binding" in warnings[-1]

    scene.nodes[threshold.id].setSelected(True)
    scene.delete_selected()
    assert threshold.id in tool.graph.blocks and "pixels" in warnings[-1]
    assert tool.definition()["inputs"]["pixels"] == {"block": threshold.id, "port": "image"}
    tool.close()


def test_boundary_opens_the_enclosing_interface_when_the_child_is_a_toolblock(
    app, tmp_path, monkeypatch,
):
    window = MainWindow(recovery_directory=tmp_path / "recovery")
    inner, _ = threshold_tool(window.registry)
    graph = Graph()
    graph.add(inner)
    outer = ToolBlock(graph, {"frame": Binding(inner.id, "pixels")}, {})
    outer.name = "Outer inspection"
    project = Graph()
    project.add(outer)
    window.replace_graph(project)
    window.show()
    window.enter_toolblock(outer)
    window.view.fit_graph(remember=False)
    app.processEvents()
    opened = []

    def inspect_dialog(dialog):
        row = dialog.table.currentRow()
        item = dialog.table.item(row, 1)
        opened.append((dialog.toolblock, dialog.owner, item.text()))
        if dialog.toolblock is inner:
            item.setText("camera")
            dialog.apply()
            return dialog.result()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(InterfaceDialog, "exec", inspect_dialog)
    panel = window.scene.boundary_panels["inputs"]
    point = panel.mapToScene(panel.anchor(0) - QPointF(80, 0))
    position = window.view.mapFromScene(point)
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=position)
    assert window.inspector.block is inner
    QTest.mouseDClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=position)
    app.processEvents()
    assert opened == [(outer, None, "frame")]

    window.enter_toolblock(inner)
    panel = window.scene.boundary_panels["inputs"]
    window.scene.edit_boundary.emit(inner, panel.direction, "pixels")
    app.processEvents()
    assert opened[-1] == (inner, outer, "pixels")
    assert outer.input_bindings["frame"] == Binding(inner.id, "camera")
    assert window.scene.boundary_panels["inputs"].entries[0].name == "camera"
    window.undo_action.trigger()
    restored = window.root_graph.blocks[outer.id]
    assert restored.input_bindings["frame"] == Binding(inner.id, "pixels")
    assert window.scene.boundary_panels["inputs"].entries[0].name == "pixels"
    window.leave_toolblock()
    window.leave_toolblock()
    assert not window.scene.boundary_panels
    window.dirty = False
    window.close()
