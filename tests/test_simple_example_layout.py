"""Keep practical examples discoverable without exposing their development bundles."""

import json
from pathlib import Path

import pytest

from opencv_dataflow.assistant_cli import example_index
from opencv_dataflow.example_notes import example_note


def test_simple_plugin_discovery_omits_dev_only(tmp_path):
    payload = '{"schema_version":1,"blocks":[],"connections":[]}'
    names = (
        "Simple Plugins/tool/pcb/project.json",
        "Simple Plugins/tool/dev/regression/project.json",
        "Simple Plugins/dev/gallery/project.json",
        "Simple Plugins/tool/DEV/hidden.json",
        "opencv tools/dev/project.json",
    )
    for name in names:
        path = tmp_path / "examples" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
    paths = {Path(r["project"]).relative_to(tmp_path / "examples").as_posix()
             for r in example_index(tmp_path)}
    assert paths == {names[0], names[-1]}


@pytest.mark.local_examples
def test_every_tool_has_documented_direct_runnable_folders():
    root = Path(__file__).resolve().parents[1] / "examples/Simple Plugins"
    layout = json.loads((root / "dev/layout.json").read_bytes())
    assert layout["tools"]
    tools = {p.name for p in root.iterdir() if p.is_dir() and p.name != "dev"}
    assert set(layout["tools"]) == tools
    note_cache = {}
    for tool, entries in layout["tools"].items():
        folder = root / tool
        assert (folder / "README.md").is_file()
        if (folder / "dev").is_dir():
            assert (folder / "dev/README.md").is_file()
        assert {p.name for p in folder.iterdir() if p.is_dir() and p.name != "dev"} == {
            entry["folder"] for entry in entries
        }
        for entry in entries:
            case = folder / entry["folder"]
            assert (case / "README.md").is_file()
            assert entry["projects"][0] == "project.json", case
            for name in entry["projects"]:
                path = case / name
                data = json.loads(path.read_bytes())
                assert data["schema_version"] == 1 and isinstance(data["blocks"], list)
                assert example_note(path, note_cache) is not None, path


@pytest.mark.local_examples
@pytest.mark.parametrize("category", ["demos", "applications"])
def test_showcase_projects_have_a_primary_entry_and_a_catalog_note(category):
    root = Path(__file__).resolve().parents[1] / "examples" / category
    note_cache = {}
    folders = set()
    for path in root.rglob("*.json"):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            data = json.loads(path.read_bytes())
        except (ValueError, OSError):
            continue
        if not isinstance(data, dict) or not {"blocks", "connections"}.issubset(data):
            continue
        assert example_note(path, note_cache), path
        folders.add(path.parent)
    assert folders
    for folder in folders:
        assert (folder / "project.json").is_file(), folder
        assert (folder / "README.md").is_file(), folder
