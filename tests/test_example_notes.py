import json

from opencv_dataflow.assistant_cli import example_index
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote, example_note


def _write_project(folder, filename):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    path.write_text(json.dumps(Graph().to_dict()), encoding="utf-8")
    return path


def test_example_notes_select_the_exact_saved_variant(tmp_path):
    folder = tmp_path / "examples" / "applications"
    accepted = _write_project(folder / "place test", "accepted.json")
    rejected = _write_project(folder / "place test", "rejected.json")
    (folder / "PROJECT_NOTES.md").write_text(
        "| [Accepted](<place%20test/accepted.json>) | U2 package | Verify nominal placement. |\n"
        "| [Rejected](<place%20test/rejected.json>) | U2 package | Report the 18 px offset. |\n"
        "| [Escape](<../applications/place%20test/rejected.json>) | Wrong | Wrong. |\n",
        encoding="utf-8",
    )

    assert example_note(accepted) == ExampleNote("U2 package", "Verify nominal placement.")
    assert example_note(rejected).purpose == "Report the 18 px offset."
    index = example_index(tmp_path)
    assert [record["note"]["purpose"] for record in index] == [
        "Verify nominal placement.", "Report the 18 px offset.",
    ]
    assert [record["project"] for record in example_index(tmp_path, "U2 OFFSET")] == [str(rejected)]
    assert [record["project"] for record in example_index(tmp_path, "applications nominal")] == [
        str(accepted),
    ]
    assert example_index(tmp_path, "nominal offset") == []


def test_local_catalog_fallback_and_private_exclusion(tmp_path):
    root = tmp_path / "examples"
    project = _write_project(root / "private" / "paint", "project.json")
    (root / "PROJECT_NOTES.local.md").write_text(
        "| [Paint](<private/paint/project.json>) | Panel &#124; fixture | Review coverage. |\n",
        encoding="utf-8",
    )
    assert example_note(project) == ExampleNote("Panel | fixture", "Review coverage.")
    assert example_index(tmp_path) == []
    assert example_index(tmp_path, "fixture coverage") == []
    ordinary = _write_project(tmp_path / "work", project.name)
    assert example_note(ordinary) is None


def test_canvas_note_follows_the_open_project(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from opencv_dataflow.app import MainWindow

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "examples" / "applications"
    project = _write_project(folder, "project.json")
    (folder / "PROJECT_NOTES.md").write_text(
        "| [Example](<project.json>) | Weld bead | Review the width trend. |\n",
        encoding="utf-8",
    )
    window = MainWindow()
    try:
        window.open_path(project)
        assert not window.example_note.isHidden()
        assert "Weld bead" in window.example_note.text()
        assert "Review the width trend." in window.example_note.text()
        assert not window.dirty
        window.open_path(_write_project(tmp_path / "work", "project.json"))
        assert window.example_note.isHidden()
        assert not window.example_note.text()
    finally:
        window.close()
        app.processEvents()
