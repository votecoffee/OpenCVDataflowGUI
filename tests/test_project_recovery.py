"""Document recovery and interrupted project publication."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.project_recovery import ProjectRecovery, recover_project
from opencv_dataflow.toolblocks import encapsulate


@pytest.mark.parametrize("damage", ["truncated", "schema", "path_context"])
def test_damaged_snapshot_falls_back_with_nested_layout_and_asset_paths(tmp_path, damage):
    registry = builtin_registry()
    job_dir = tmp_path / "existing job"
    job_dir.mkdir()
    source_path = job_dir / "inspection.json"
    image_path = job_dir / "fixture.png"
    expected = np.arange(36, dtype=np.uint8).reshape(6, 6)
    assert cv2.imwrite(str(image_path), expected)
    graph = Graph()
    leaf = graph.add(
        registry.create(
            "input.file", block_id="source",
            parameters={"path": image_path.name, "path_base": "project", "color_format": "gray"},
        )
    )
    tool = encapsulate(graph, [leaf.id], "Acquire fixture", registry)
    graph.save(source_path)
    original = source_path.read_bytes()
    store = ProjectRecovery(tmp_path / "recovery", source_path)
    tool.position = [111, 39]
    graph.viewport = {"center": [150, 74], "zoom": 1.25}
    graph.groups = [{"id": "fixture", "name": "Fixture", "members": [tool.id]}]
    previous = store.write(graph)
    tool.position = [901, 410]
    newest = store.write(graph)
    other = ProjectRecovery(store.directory, source_path)
    other_path = other.write(graph)

    if damage == "truncated":
        newest.write_text('{"recovery_version": 1,', encoding="utf-8")
    else:
        damaged = json.loads(newest.read_text(encoding="utf-8"))
        if damage == "schema":
            damaged["project"]["schema_version"] = -1
        else:
            del damaged["project_dir"]
        newest.write_text(json.dumps(damaged), encoding="utf-8")
    recovered = recover_project(newest, registry)
    try:
        assert recovered.snapshot == previous
        assert recovered.source == source_path
        assert recovered.graph.project_dir == tool.graph.project_dir == job_dir
        restored = recovered.graph.blocks[tool.id]
        assert restored.position == [111, 39]
        assert recovered.graph.viewport == graph.viewport and recovered.graph.groups == graph.groups
        recovered.graph.run()
        raster = restored.graph.blocks["source"].last_output_images["image"]
        np.testing.assert_array_equal(raster, expected)
        assert source_path.read_bytes() == original
        assert newest.exists() and other_path.exists()
        store.clear()
        assert not newest.exists() and not previous.exists()
        assert other_path.exists()
    finally:
        recovered.graph.close()
        graph.close()


def test_interrupted_autosave_preserves_usable_snapshot_and_can_retry(tmp_path, monkeypatch):
    graph = Graph()
    registry = builtin_registry()
    block = graph.add(registry.create("input.demo"))
    store = ProjectRecovery(tmp_path)
    block.name = "First edit"
    first = store.write(graph)
    block.name = "Second edit"
    second = store.write(graph)
    before = {path: path.read_bytes() for path in (first, second)}
    assert first != second

    def interrupted(source, target):
        raise OSError("Interrupted publication")

    block.name = "Third edit"
    with monkeypatch.context() as change:
        change.setattr(Path, "replace", interrupted)
        with pytest.raises(OSError, match="Interrupted publication"):
            store.write(graph)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
    latest = store.write(graph)
    assert latest == first  # Retry writes the same slot and leaves the other generation intact.
    assert second.read_bytes() == before[second]
    restored = recover_project(latest, registry)
    try:
        assert restored.graph.blocks[block.id].name == "Third edit"
        assert len(list(tmp_path.iterdir())) == 2
        store.clear(preserve=latest)
        assert set(tmp_path.iterdir()) == {first, second}
    finally:
        restored.graph.close()
        graph.close()


def test_interrupted_save_preserves_program_and_foreign_temp(tmp_path, monkeypatch):
    registry = builtin_registry()
    graph = Graph()
    block = graph.add(registry.create("input.demo"))
    project = tmp_path / "inspection.json"
    graph.save(project)
    original = project.read_bytes()
    foreign = tmp_path / "inspection.json.tmp"
    foreign.write_bytes(b"another writer")

    def interrupted(source, destination):
        assert source.parent == tmp_path and source != foreign
        assert destination == project
        raise OSError("Interrupted project save")

    block.name = "Unsaved edit"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupted)
        with pytest.raises(OSError, match="Interrupted project save"):
            graph.save(project)
    assert project.read_bytes() == original
    assert foreign.read_bytes() == b"another writer"
    assert set(tmp_path.iterdir()) == {project, foreign}
    graph.save(project)
    assert b"Unsaved edit" in project.read_bytes()
    assert foreign.read_bytes() == b"another writer"
    graph.close()
