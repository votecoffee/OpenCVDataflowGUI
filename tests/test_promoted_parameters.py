"""Public ToolBlock settings in the runner, persisted project, API and editor."""

import copy

import numpy as np
import pytest
from PySide6.QtWidgets import QComboBox, QDialog, QMessageBox

from opencv_dataflow.app import MainWindow
from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.block_xml import load_block_xml, save_block_xml
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Block, Graph, Port, Result
from opencv_dataflow.examples import parallel_parts_graph
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.program_documentation import render_program_documentation
from opencv_dataflow.recipes import reference
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolblock_editor import InterfaceDialog
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock, encapsulate


def threshold_tool(registry, parameter_inputs=()):
    graph = Graph()
    leaf = graph.add(
        registry.create("cv.threshold", block_id="threshold", parameters={"value": 90})
    )
    tool = ToolBlock(
        graph,
        {"image": Binding(leaf.id, "image"), "wired_threshold": Binding(leaf.id, "value")},
        {"image": Binding(leaf.id, "image"), "used": Binding(leaf.id, "threshold")},
        parameter_bindings={
            "cutoff": ParameterBinding(leaf.id, "value"),
            "method": ParameterBinding(leaf.id, "mode"),
            "invert": ParameterBinding(leaf.id, "invert"),
            "maximum": ParameterBinding(leaf.id, "max_value"),
        },
        parameter_inputs=parameter_inputs,
        parameters={"cutoff": 145},
    )
    return tool, leaf


def test_promoted_values_follow_child_recipe_and_wired_precedence(monkeypatch):
    tool, leaf = threshold_tool(builtin_registry(), ("cutoff",))
    image = np.array([[20, 100, 160, 250]], np.uint8)
    configured = leaf.parameters

    assert tool.execute({"image": image}).outputs["used"] == 145
    assert tool.execute({"image": image, "cutoff": 165}).outputs["used"] == 165
    assert tool.execute({"image": image}).outputs["used"] == 145
    assert tool.parameter_choices["method"] == leaf.parameter_choices["mode"]
    assert tool.parameter_ranges["cutoff"] == leaf.parameter_ranges["value"]
    assert leaf.parameters is configured and leaf.parameters["value"] == 90

    recipe = tool.graph.recipes.put("Production", {"threshold": 180})
    tool.graph.recipes.activate(reference(recipe), project_default=True)
    leaf.recipe_bindings = {"value": "settings.threshold"}
    assert tool.execute({"image": image}).outputs["used"] == 180
    assert leaf.last_recipe_parameters == {"value": 180}
    assert tool.execute({"image": image, "cutoff": 165}).outputs["used"] == 180
    assert tool.execute(
        {"image": image, "cutoff": 165, "wired_threshold": 55}
    ).outputs["used"] == 55
    assert tool.parameters["cutoff"] == 145 and leaf.parameters is configured

    def fail(_values):
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(leaf, "process", fail)
    assert tool.execute({"image": image}) is None
    assert tool.state == "error" and "fixture failure" in tool.error
    assert leaf.parameters is configured and tool.parameters["cutoff"] == 145
    tool.close()


def test_wired_parameters_validate_values_and_ticket_identity():
    tool, leaf = threshold_tool(builtin_registry(), ("cutoff", "method", "invert", "maximum"))
    image = np.array([[20, 100, 160, 250]], np.uint8)
    clock = TicketClock()
    first, second = clock.issue("camera"), clock.issue("camera")
    matching = {
        "image": ValuePacket(image, {"ticket": first}),
        "cutoff": ValuePacket(150, {"ticket": first}),
    }
    assert tool.execute(matching).outputs["used"] == 150
    for supplied, error in (
        ({"cutoff": "150"}, "cutoff"),
        ({"maximum": -1}, "maximum"),
        ({"method": "not a mode"}, "method"),
        ({"method": "trunc", "invert": True}, "invert"),
        ({"cutoff": ValuePacket(150, {"ticket": second})}, "different tickets"),
    ):
        assert tool.execute({**matching, **supplied}) is None
        assert tool.error_kind == "invalid" and error in tool.error.casefold()
        assert not tool.current_emissions
        assert tool.parameters["cutoff"] == 145 and leaf.parameters["value"] == 90
    tool.close()


def test_wired_parameter_connection_waits_and_preserves_the_renamed_target(tmp_path):
    class Setting(Block):
        type_id = "test.setting"
        outputs = (Port("value", "float"),)
        defaults = {"emit": True}

        def process(self, inputs):
            return Result({"value": 102.0 if self.parameters["emit"] else NO_VALUE})

    registry = builtin_registry()
    registry.register(Setting)
    graph = Graph()
    setting = graph.add(Setting())
    tool, child = threshold_tool(registry, ("cutoff",))
    graph.add(tool)
    graph.connect(setting.id, "value", tool.id, "cutoff")
    fresh = {"value_limit": tool.parameter_bindings["cutoff"]}
    tool.update_interface(
        tool.input_bindings, tool.output_bindings, graph, parameter_bindings=fresh
    )
    assert graph.connections[0].input == "value_limit"
    assert tool.parameters == {"value_limit": 145}
    with pytest.raises(ValueError, match="Disconnect public terminal"):
        tool.update_interface(
            tool.input_bindings, tool.output_bindings, graph, parameter_inputs=()
        )
    assert tool.parameter_inputs == ("value_limit",)

    path = tmp_path / "inspection.json"
    graph.save(path)
    with ProjectSession.open(path, registry) as session:
        record = next(port for port in session.inspect()["ports"] if port["id"] == tool.id)
        promoted = record["promoted_parameters"]["value_limit"]
        assert promoted["input"] == "value_limit"
        assert promoted["binding"] == {"block": child.id, "parameter": "value"}
        restored = session.graph.blocks[tool.id]
        assert restored.definition()["toolblock_version"] == 3
        image = np.zeros((4, 4), np.uint8)
        injected = {(restored.id, "image"): image}
        session.graph.run(injected=injected)
        assert restored.last_result.outputs["used"] == 102
        session.graph.blocks[setting.id].parameters["emit"] = False
        session.graph.run(injected=injected)
        assert restored.state == "inactive" and not restored.current_emissions
        documentation = render_program_documentation(session.graph, "Inspection")
        assert "Wire input" in documentation
    preset = tmp_path / "wired.core.toolblock.xml"
    save_block_xml(tool, preset)
    loaded = load_block_xml(graph, tool.id, preset, registry)
    assert loaded.parameter_inputs == ("value_limit",)
    assert loaded.inputs == tool.inputs
    loaded.close()
    graph.close()


def test_wired_parameter_version_and_nested_rename():
    registry = builtin_registry()
    inner, _ = threshold_tool(registry, ("cutoff",))
    graph = Graph()
    graph.add(inner)
    outer = ToolBlock(
        graph,
        {"image": Binding(inner.id, "image"), "threshold": Binding(inner.id, "cutoff")},
        {"used": Binding(inner.id, "used")},
    )
    renamed = {**inner.parameter_bindings, "limit": inner.parameter_bindings["cutoff"]}
    del renamed["cutoff"]
    inner.update_interface(
        inner.input_bindings, inner.output_bindings, graph, outer, parameter_bindings=renamed
    )
    assert outer.input_bindings["threshold"] == Binding(inner.id, "limit")
    definition = outer.definition()
    restored = ToolBlock.from_definition(definition, registry)
    image = np.zeros((4, 4), np.uint8)
    assert restored.execute({"image": image, "threshold": 109}).outputs["used"] == 109
    bad = definition["graph"]["blocks"][0]["toolblock"]
    bad["toolblock_version"] = 2
    with pytest.raises(ValueError, match="Wired parameters require ToolBlock version 3"):
        ToolBlock.from_definition(definition, registry)
    bad["toolblock_version"] = 3
    for names in (["limit", "limit"], ["image"], ["missing"], "limit", []):
        bad["parameter_inputs"] = names
        with pytest.raises(ValueError, match="arameter"):
            ToolBlock.from_definition(definition, registry)
    outer.close()
    restored.close()


def test_wiring_refuses_queued_inputs_and_name_collisions():
    registry = builtin_registry()
    tool, _ = threshold_tool(registry)
    graph = Graph()
    graph.add(tool)
    colliding = {"image": tool.parameter_bindings["cutoff"]}
    with pytest.raises(ValueError, match="conflicts with a public input"):
        tool.update_interface(
            tool.input_bindings, tool.output_bindings, graph,
            parameter_bindings=colliding, parameter_inputs=("image",),
        )
    tool.graph.add(registry.create("flow.image_queue"))
    with pytest.raises(ValueError, match="Place wired parameters after"):
        tool.update_interface(
            tool.input_bindings, tool.output_bindings, graph, parameter_inputs=("cutoff",),
        )
    assert tool.parameter_inputs == () and tool.definition()["toolblock_version"] == 2
    graph.close()


def test_promoted_parameter_types_and_cross_field_errors_are_named():
    tool, _ = threshold_tool(builtin_registry())
    with pytest.raises(ValidationError) as wrong_type:
        tool.validate_parameters({**tool.parameters, "cutoff": True})
    assert wrong_type.value.fields == ("cutoff",)
    with pytest.raises(ValidationError) as cross_field:
        tool.validate_parameters({**tool.parameters, "method": "trunc", "invert": True})
    assert set(cross_field.value.fields) == {"method", "invert"}
    tool.close()


def test_parameter_binding_rename_and_nested_grouping_preserve_outer_value():
    registry = builtin_registry()
    inner, leaf = threshold_tool(registry)
    middle = Graph()
    middle.add(inner)
    outer = ToolBlock(
        middle,
        {"image": Binding(inner.id, "image")},
        {"used": Binding(inner.id, "used")},
        parameter_bindings={"final_cutoff": ParameterBinding(inner.id, "cutoff")},
        parameters={"final_cutoff": 190},
    )
    with pytest.raises(ValueError, match="enclosing promotion"):
        inner.update_interface(
            inner.input_bindings, inner.output_bindings, middle, outer, parameter_bindings={}
        )
    renamed = {**inner.parameter_bindings, "threshold_value": inner.parameter_bindings["cutoff"]}
    del renamed["cutoff"]
    inner.update_interface(
        inner.input_bindings, inner.output_bindings, middle, outer, parameter_bindings=renamed
    )
    assert outer.parameter_bindings["final_cutoff"] == ParameterBinding(inner.id, "threshold_value")
    assert inner.parameters["threshold_value"] == 145

    child = encapsulate(inner.graph, [leaf.id], "Threshold stage", registry, inner)
    binding = ParameterBinding(child.id, "threshold_value")
    assert inner.parameter_bindings["threshold_value"] == binding
    assert child.parameter_bindings["threshold_value"] == ParameterBinding(leaf.id, "value")
    image = np.zeros((4, 4), np.uint8)
    assert outer.execute({"image": image}).outputs["used"] == 190
    assert child.parameters["threshold_value"] == 90 and inner.parameters["threshold_value"] == 145
    outer.close()


def test_promoted_settings_roundtrip_through_package_project_api_and_xml(tmp_path):
    registry = builtin_registry()
    tool, leaf = threshold_tool(registry)
    package = tmp_path / "threshold.toolblock.json"
    tool.export(package)
    assert tool.definition()["toolblock_version"] == 2
    a = ToolBlock.read(package, registry)
    b = ToolBlock.read(package, registry)
    a.parameters["cutoff"] = 170
    assert b.parameters["cutoff"] == 145
    assert a.graph.blocks[leaf.id].parameters["value"] == 90

    project = Graph()
    project.add(a)
    path = tmp_path / "inspection.json"
    project.save(path)
    malformed = copy.deepcopy(project.to_dict())
    malformed["blocks"][0]["toolblock"]["toolblock_version"] = 1
    with pytest.raises(ValueError, match="require ToolBlock version 2"):
        Graph.from_dict(malformed, registry)

    with ProjectSession.open(path, registry) as session:
        public = session.inspect()["ports"][0]["promoted_parameters"]
        assert public["cutoff"]["binding"] == {"block": leaf.id, "parameter": "value"}
        assert public["method"]["choices"] == list(tool.parameter_choices["method"])
        session.apply([{"op": "update", "id": a.id, "fields": {"parameters": {"cutoff": 205}}}])
        assert session.graph.blocks[a.id].parameters["cutoff"] == 205
        assert session.graph.blocks[a.id].graph.blocks[leaf.id].parameters["value"] == 90
        preset = tmp_path / "threshold.core.toolblock.xml"
        save_block_xml(session.graph.blocks[a.id], preset)
        loaded = load_block_xml(project, a.id, preset, registry)
        assert loaded.parameters["cutoff"] == 205
        assert loaded.parameter_bindings == a.parameter_bindings
        documentation = render_program_documentation(project, "Inspection")
        assert "Promoted parameters" in documentation and "Threshold.value" in documentation
    project.close()
    a.close()
    b.close()
    tool.close()


def test_editor_promotes_typed_settings_and_restores_them(app, monkeypatch):
    window = MainWindow()
    graph = window.graph
    child = next(b for b in graph.blocks.values() if b.type_id == "cv.gaussian_blur")
    tool = encapsulate(graph, [child.id], "Preprocess", window.registry)
    window.scene.rebuild(tool.id)
    window.mark_dirty()

    dialog = InterfaceDialog(tool, graph)
    dialog.add_terminal("parameters", "blur_size", ParameterBinding(child.id, "kernel"))
    dialog.table.cellWidget(dialog.table.rowCount() - 1, 2).setChecked(True)
    dialog.add_terminal("parameters", "border_mode", ParameterBinding(child.id, "border"))
    dialog.apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    window.scene.rebuild(tool.id)
    window.mark_dirty()

    field = window.inspector.fields["blur_size"]
    border = window.inspector.fields["border_mode"]
    assert isinstance(border, QComboBox) and border.findText("replicate") >= 0
    field.setText("4")
    assert not window.inspector.apply() and "odd" in field.toolTip()
    field.setText("7")
    border.setCurrentText("replicate")
    assert window.inspector.apply()
    assert tool.parameters == {"blur_size": 7, "border_mode": "replicate"}
    assert tool.graph.blocks[child.id].parameters["kernel"] == 5

    window.replace_graph(Graph.from_dict(graph.to_dict(), window.registry))
    restored = window.graph.blocks[tool.id]
    assert restored.parameters == {"blur_size": 7, "border_mode": "replicate"}
    size = next(port for port in restored.inputs if port.name == "blur_size")
    assert size.kind == "integer" and not size.required and size.required_when_connected
    window.enter_toolblock(restored)
    window.scene.nodes[child.id].setSelected(True)
    assert "Preprocess / blur_size" in window.inspector.fields["kernel"].toolTip()
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    window.scene.delete_selected()
    assert child.id in window.graph.blocks and "blur_size" in warnings[0]
    window.dirty = False
    window.close()


def test_parallel_inspection_clones_the_saved_promoted_template():
    registry = builtin_registry()
    graph = parallel_parts_graph(registry)
    block = next(b for b in graph.blocks.values() if b.type_id == "flow.inspect_each")
    tool = block.inspection
    tool.update_interface(
        tool.input_bindings,
        tool.output_bindings,
        graph,
        parameter_bindings={"blob_count": ParameterBinding("part_blobs", "expected_count")},
    )
    tool.parameters["blob_count"] = 2
    restored = Graph.from_dict(graph.to_dict(), registry)
    restored.run()
    result = restored.blocks[block.id].last_result
    assert result is not None, restored.blocks[block.id].error
    assert result.outputs["pass_count"] == 0 and result.outputs["fail_count"] == 25
    assert tool.graph.blocks["part_blobs"].parameters["expected_count"] == 1
    graph.close()
    restored.close()


def test_save_as_preserves_public_aliases_named_like_project_path_fields(tmp_path):
    class Labels(Block):
        type_id = "custom.labels"
        defaults = {"style": "project", "primary": "part A", "secondary": "part B"}

    registry = builtin_registry()
    registry.register(Labels)
    inner = Graph()
    child = inner.add(registry.create(Labels.type_id))
    tool = ToolBlock(
        inner,
        {},
        {},
        parameter_bindings={
            "path_base": ParameterBinding(child.id, "style"),
            "path": ParameterBinding(child.id, "primary"),
            "recipe_path": ParameterBinding(child.id, "secondary"),
        },
    )
    graph = Graph()
    graph.add(tool)
    graph.bind_project_dir(tmp_path)
    new = tmp_path / "new"
    new.mkdir()
    path = new / "job.json"
    graph.save(path)
    restored = Graph.load(path, registry)
    assert (
        restored.blocks[tool.id].parameters
        == tool.parameters
        == {
            "path_base": "project",
            "path": "part A",
            "recipe_path": "part B",
        }
    )
    graph.close()
    restored.close()


def test_nested_promotion_loads_with_the_saved_asset_directory(tmp_path):
    class SealedRecipe(Block):
        type_id = "test.sealed_recipe"
        defaults = {"recipe_path": "assets/recipe.txt", "limit": 1}

        def validate_parameters(self, parameters=None):
            super().validate_parameters(parameters)
            values = self.parameters if parameters is None else parameters
            if self.project_dir is None:
                raise ValidationError("Recipe needs a saved project directory", "recipe_path")
            if (self.project_dir / values["recipe_path"]).read_text(encoding="utf-8") != "trained":
                raise ValidationError("Recipe content differs", "recipe_path")

    source = tmp_path / "source"
    (source / "assets").mkdir(parents=True)
    (source / "assets/recipe.txt").write_text("trained", encoding="utf-8")
    registry = builtin_registry()
    registry.register(SealedRecipe)
    inner = Graph()
    leaf = inner.add(SealedRecipe(block_id="recipe"))
    detailed = ToolBlock(
        inner,
        {},
        {},
        parameter_bindings={"limit": ParameterBinding(leaf.id, "limit")},
        block_id="detailed",
    )
    middle = Graph()
    middle.add(detailed)
    outer = ToolBlock(
        middle,
        {},
        {},
        parameter_bindings={"limit": ParameterBinding(detailed.id, "limit")},
        parameters={"limit": 3},
        block_id="outer",
    )
    graph = Graph()
    graph.bind_project_dir(source)
    graph.add(outer)
    filename = source / "asset_check.json"
    graph.save(filename)

    with ProjectSession.open(filename, registry) as session:
        assert session.graph.blocks["outer"].parameters["limit"] == 3
        session.apply([{"op": "arrange"}])
        renamed = tmp_path / "renamed" / "copied.json"
        renamed.parent.mkdir()
        session.save(renamed)
    assert (renamed.parent / "assets/recipe.txt").read_text(encoding="utf-8") == "trained"
    with ProjectSession.open(renamed, registry) as session:
        assert session.graph.blocks["outer"].parameters["limit"] == 3
