"""Versioned ToolBlock copies, file preservation, and desktop library access."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QInputDialog

from opencv_dataflow.app import MainWindow
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Block, Graph, Port, Result
from opencv_dataflow.toolblock_library import ToolBlockLibrary
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock


class FileProbe(Block):
    type_id = "test.library_asset_probe"
    outputs = (Port("contents", "data"),)
    defaults = {"recipe_path": "assets/recipe.txt", "source_path": "sample.txt"}
    project_path_parameters = ("source_path",)

    def process(self, inputs):
        return Result({"contents": [
            (self.project_dir / self.parameters["recipe_path"]).read_text(encoding="utf-8"),
            (self.project_dir / self.parameters["source_path"]).read_text(encoding="utf-8"),
        ]})


def threshold_tool(registry, value):
    graph = Graph()
    child = graph.add(registry.create("cv.threshold", block_id="child"))
    tool = ToolBlock(
        graph,
        {"image": Binding(child.id, "image")},
        {"mask": Binding(child.id, "image")},
        parameter_bindings={"cutoff": ParameterBinding(child.id, "value")},
        parameter_inputs=("cutoff",),
        parameters={"cutoff": value},
    )
    tool.name = "Threshold job"
    return tool


def test_library_revisions_survive_restart_and_embed_independent_instances(tmp_path):
    registry = builtin_registry()
    root = tmp_path / "library"
    original = threshold_tool(registry, 40)
    library = ToolBlockLibrary(root)
    first = library.publish("Package inspection", original, registry)
    original.parameters["cutoff"] = 190
    second = library.publish("Package inspection", original, registry)
    assert (first.revision, second.revision) == (1, 2)
    assert first.sha256 != second.sha256

    reopened = ToolBlockLibrary(root)
    assert reopened.scan() == ([second, first], [])
    a, b = [reopened.instantiate(entry, registry) for entry in (first, second)]
    assert (a.parameters["cutoff"], b.parameters["cutoff"]) == (40, 190)
    assert a.id != b.id and a.graph is not b.graph
    assert a.parameter_inputs == ("cutoff",)
    graph = Graph()
    graph.add(a)
    graph.add(b)
    filename = tmp_path / "embedded.json"
    graph.save(filename)
    # Existing jobs use the embedded graph after the originating library has moved.
    root.rename(tmp_path / "relocated")
    restored = Graph.load(filename, registry)
    assert restored.blocks[a.id].library_origin == first.origin
    assert restored.blocks[b.id].library_origin == second.origin
    assert restored.blocks[a.id].parameters["cutoff"] == 40
    restored.close()
    graph.close()
    original.close()


def test_library_asset_copies_keep_original_references_and_refuse_tampering(tmp_path):
    registry = builtin_registry()
    registry.register(FileProbe)
    root = tmp_path / "original"
    (root / "assets").mkdir(parents=True)
    (root / "assets/recipe.txt").write_text("taught recipe", encoding="utf-8")
    (root / "sample.txt").write_text("separate image file", encoding="utf-8")
    child_graph = Graph()
    child = child_graph.add(FileProbe())
    child_graph.bind_project_dir(root)
    tool = ToolBlock(child_graph, {}, {"contents": Binding(child.id, "contents")})
    library = ToolBlockLibrary(tmp_path / "library")
    entry = library.publish("Asset job", tool, registry)
    assert child.parameters["source_path"] == "sample.txt"
    assert entry.asset_hashes.keys() == {"assets/recipe.txt"}
    (root / "assets/recipe.txt").write_text("edited draft", encoding="utf-8")
    library.root.rename(tmp_path / "moved-library")
    library = ToolBlockLibrary(tmp_path / "moved-library")
    with pytest.raises(ValueError, match="Unavailable block type: test.library_asset_probe"):
        library.instantiate(entry, builtin_registry())
    instance = library.instantiate(entry, registry)
    assert Path(instance.graph.blocks[child.id].parameters["source_path"]) == root / "sample.txt"
    instance.close()
    project = Graph()
    with pytest.raises(ValueError, match="Save the destination project"):
        library.insert(entry, registry, project)
    assert not project.blocks
    destination = tmp_path / "destination"
    (destination / "assets").mkdir(parents=True)
    conflicting = destination / "assets/recipe.txt"
    conflicting.write_text("another job's recipe", encoding="utf-8")
    project.bind_project_dir(destination)
    with pytest.raises(FileExistsError, match="existing asset"):
        library.insert(entry, registry, project)
    assert not project.blocks
    assert conflicting.read_text(encoding="utf-8") == "another job's recipe"
    conflicting.unlink()
    instance = library.insert(entry, registry, project)
    assert instance.execute({}).outputs["contents"] == ["taught recipe", "separate image file"]

    saved_recipe = library.root / entry.key / "assets/recipe.txt"
    saved_recipe.write_text("damaged", encoding="utf-8")
    with pytest.raises(ValueError, match="asset checksum"):
        library.instantiate(entry, registry)
    assert instance.execute({}).outputs["contents"][0] == "taught recipe"
    relocated = tmp_path / "save-as"
    relocated.mkdir()
    filename = relocated / "inspection.json"
    project.save(filename)
    reopened = Graph.load(filename, registry)
    assert reopened.blocks[instance.id].execute({}).outputs["contents"] == [
        "taught recipe", "separate image file",
    ]
    reopened.close()
    project.close()
    tool.close()


def test_incomplete_and_tampered_library_entries_are_reported_independently(tmp_path):
    registry = builtin_registry()
    block = threshold_tool(registry, 20)
    library = ToolBlockLibrary(tmp_path)
    first = library.publish("Inspection", block, registry)
    second = library.publish("Inspection", block, registry)
    (library.root / first.key / "toolblock.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="definition checksum"):
        library.instantiate(first, registry)
    (library.root / first.key / "library.json").write_text("broken", encoding="utf-8")
    entries, unavailable = library.scan()
    assert entries == [second] and len(unavailable) == 1
    assert first.key in unavailable[0]
    assert library.publish("Inspection", block, registry).revision == 3
    block.close()


def test_concurrent_publications_get_distinct_revisions(tmp_path):
    registry = builtin_registry()
    blocks = [threshold_tool(registry, value) for value in (100, 200)]
    library = ToolBlockLibrary(tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(library.publish, "Concurrent job", block, registry) for block in blocks]
        entries = [job.result() for job in jobs]
    assert {entry.revision for entry in entries} == {1, 2}
    for block, entry in zip(blocks, entries, strict=True):
        imported = library.instantiate(entry, registry)
        assert imported.parameters == block.parameters
        imported.close()
        block.close()


def test_desktop_publish_and_insert_from_reopened_library(app, tmp_path, monkeypatch):
    library_directory = tmp_path / "toolblocks"
    options = {"recovery_directory": tmp_path / "recovery", "library_directory": library_directory}
    window = MainWindow(**options)
    warnings = []
    monkeypatch.setattr(window, "warn", warnings.append)
    first = threshold_tool(window.registry, 60)
    window.insert_block(first)
    monkeypatch.setattr(
        QInputDialog, "getText", lambda *args, **kwargs: ("Inspection limits", True)
    )
    window.publish_toolblock()
    first.parameters["cutoff"] = 85
    window.publish_toolblock()
    assert len(window.saved_library_entries) == 2 and not warnings
    window.dirty = False
    window.close()

    fresh = MainWindow(**options)
    monkeypatch.setattr(fresh, "warn", warnings.append)
    menu = next(
        action.menu() for action in fresh.menuBar().actions() if action.text() == "&ToolBlocks"
    )
    next(action for action in menu.actions() if action.text() == "Refresh saved library").trigger()
    items = fresh.library.findItems(
        "Inspection limits · r1", Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive,
    )
    assert len(items) == 1 and not warnings
    fresh.add_block(items[0])
    assert fresh.inspector.block.parameters["cutoff"] == 60
    assert fresh.inspector.block.library_origin["revision"] == 1
    fresh.dirty = False
    fresh.close()
