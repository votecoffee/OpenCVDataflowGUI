"""Compatibility of persisted graphs and explicit migration copies."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow import assistant_cli
from opencv_dataflow.block_xml import load_block_xml, save_block_xml
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.project_schema import PROJECT_SCHEMA_REVISION, migrate_project
from opencv_dataflow.toolblocks import ToolBlock, encapsulate

FIXTURES = Path(__file__).parent / "fixtures" / "project_schema"


def test_published_project_and_toolblock_open_and_run(tmp_path):
    registry = builtin_registry()
    source = tmp_path / "brick_edges" / "brick_edges.json"
    source.parent.mkdir()
    original = (FIXTURES / source.name).read_bytes()
    source.write_bytes(original)
    asset = tmp_path / "assets" / "brick.png"
    asset.parent.mkdir()
    image = np.zeros((64, 80), np.uint8)
    image[12:52, 20:60] = 255
    assert cv2.imwrite(str(asset), image)
    graph = Graph.load(source, registry)
    try:
        assert len(graph.project_migrations) == 1
        graph.run()
        output = graph.blocks["edges"].last_result.outputs["image"]
        assert output.shape == image.shape and np.count_nonzero(output) > 0
        assert source.read_bytes() == original
    finally:
        graph.close()

    template = FIXTURES / "inspect_shapes.toolblock.json"
    tool = ToolBlock.read(template, registry)
    try:
        assert len(tool.graph.project_migrations) == 2
        copy_path = tmp_path / template.name
        tool.export(copy_path)
        restored = ToolBlock.read(copy_path, registry)
        try:
            assert restored.definition() == tool.definition()
            assert not restored.graph.project_migrations
        finally:
            restored.close()
    finally:
        tool.close()


def test_editor_opens_and_copies_legacy_project_without_changing_source(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from opencv_dataflow.app import MainWindow

    baseline = (FIXTURES / "brick_edges.json").read_bytes()
    source = tmp_path / "source.json"
    output = tmp_path / "upgraded.json"
    source.write_bytes(baseline)
    window = MainWindow(recovery_directory=tmp_path / "recovery")
    window.open_path(source)
    assert window.path == source and not window.dirty
    assert window.statusBar().currentMessage().endswith("Project format upgraded in memory")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(output), ""))
    assert window.save_project(save_as=True)
    assert source.read_bytes() == baseline
    assert json.loads(output.read_bytes())["schema_revision"] == 1
    assert window.close()


def test_migrate_copies_nested_project_preserving_layout_assets_and_validation(
    tmp_path, capsys, monkeypatch
):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()
    registry = builtin_registry()
    graph = Graph()
    source = graph.add(
        registry.create(
            "input.file",
            block_id="camera",
            parameters={"path": "reference.png", "path_base": "project"},
        )
    )
    judge = graph.add(registry.create("inspect.final_judgment", block_id="judge"))
    graph.connect(source.id, "image", judge.id, "value")
    job = encapsulate(graph, [judge.id], "Inspect", registry)
    job.graph.blocks[judge.id].exposed_inputs = ["value", "passed"]
    job.graph.groups = [{"id": "nested-group", "name": "Decision", "members": [judge.id]}]
    job.graph.viewport = {"center": [55, 70], "zoom": 2.0}
    graph.groups = [{"id": "outer-group", "name": "Inspection", "members": [job.id]}]
    graph.viewport = {"center": [500, 200], "zoom": 0.6}
    graph.validation_sets = [
        {
            "id": "reference",
            "name": "Reference images",
            "source": source.id,
            "cases": [{"id": "sample", "path": "reference.png", "expectation": "must_pass"}],
        }
    ]
    graph.set_program({"assets": ["calibration.json"]})
    assert cv2.imwrite(str(old / "reference.png"), np.full((12, 12), 75, np.uint8))
    sealed_asset = b'{"calibration":"synthetic"}\n'
    (old / "calibration.json").write_bytes(sealed_asset)
    data = graph.to_dict()
    del data["schema_revision"]
    inner = next(b["toolblock"]["graph"] for b in data["blocks"] if b["id"] == job.id)
    del inner["schema_revision"]
    original_data = deepcopy(data)
    migrated, changes = migrate_project(data)
    assert data == original_data and migrated["schema_revision"] == 1
    assert [step.scope for step in changes] == [(), (job.id,)]
    assert changes[-1].restored_reason_inputs == ("judge",)

    original, output = old / "job.json", new / "job.json"
    original.write_text(json.dumps(data), encoding="utf-8")
    original_bytes = original.read_bytes()

    def unexpected_run(*args, **kwargs):
        pytest.fail("Project migration executed processing")

    monkeypatch.setattr(Graph, "run", unexpected_run)
    assert assistant_cli.main(["migrate", str(original)]) == 0
    report = json.loads(capsys.readouterr().out)["data"]
    assert report["source_sha256"] == sha256(original_bytes).hexdigest()
    assert report["output"] is None and report["migrations"][-1]["restored_reason_inputs"] == [
        "judge"
    ]
    assert not output.exists() and original.read_bytes() == original_bytes
    assert assistant_cli.main(["migrate", str(original), "--output", str(original)]) == 2
    capsys.readouterr()
    assert assistant_cli.main(["migrate", str(original), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)["data"]
    assert Path(report["output"]["path"]) == output
    assert original.read_bytes() == original_bytes
    assert (new / "calibration.json").read_bytes() == sealed_asset

    restored = Graph.load(output, registry)
    try:
        nested = restored.blocks[job.id]
        assert not restored.project_migrations
        assert nested.graph.blocks[judge.id].exposed_inputs == ["value", "passed", "reasons"]
        assert (nested.graph.viewport, nested.graph.groups) == (
            job.graph.viewport,
            job.graph.groups,
        )
        assert (restored.viewport, restored.groups) == (graph.viewport, graph.groups)
        assert restored.connections == graph.connections
        assert nested.input_bindings == job.input_bindings
        assert nested.output_bindings == job.output_bindings
        case = restored.validation_sets[0]["cases"][0]
        assert (new / case["path"]).resolve() == old / "reference.png"
        assert (
            new / restored.blocks[source.id].parameters["path"]
        ).resolve() == old / "reference.png"
        assert {**case, "path": "reference.png"} == graph.validation_sets[0]["cases"][0]
    finally:
        restored.close()
        graph.close()
    output_bytes = output.read_bytes()
    assert assistant_cli.main(["migrate", str(original), "--output", str(output)]) == 3
    capsys.readouterr()
    assert output.read_bytes() == output_bytes


@pytest.mark.parametrize("bad_revision", [PROJECT_SCHEMA_REVISION + 1, "1", True])
def test_future_or_invalid_nested_revision_fails_before_block_construction(bad_revision):
    registry = builtin_registry()
    graph = Graph()
    inspect = graph.add(registry.create("flow.inspect_each", block_id="inspect-parts"))
    data = graph.to_dict()
    data["blocks"][0]["inspection"]["graph"]["schema_revision"] = bad_revision

    class NoConstruction:
        def create(self, *args, **kwargs):
            pytest.fail("Unsupported file must fail validation before loading blocks")

    with pytest.raises(
        ValueError, match="Job / inspect-parts: Unsupported project schema revision"
    ):
        Graph.from_dict(data, NoConstruction())
    inspect.close()


def test_current_project_and_block_xml_keep_intentionally_hidden_reasons(tmp_path):
    registry = builtin_registry()
    graph = Graph()
    judge = graph.add(registry.create("inspect.final_judgment", block_id="judge"))
    judge.exposed_inputs = ["value", "passed"]
    restored = Graph.from_dict(graph.to_dict(), registry)
    assert restored.blocks[judge.id].exposed_inputs == judge.exposed_inputs
    preset = tmp_path / "judge.inspect.final_judgment.xml"
    save_block_xml(judge, preset)
    applied = load_block_xml(graph, judge.id, preset, registry)
    assert applied.exposed_inputs == ["value", "passed"]
    exported = preset.read_text(encoding="utf-8")
    preset.write_text(exported.replace(' project_revision="1"', "", 1), encoding="utf-8")
    applied = load_block_xml(graph, judge.id, preset, registry)
    assert applied.exposed_inputs == ["value", "passed", "reasons"]
    restored.close()
    graph.close()
