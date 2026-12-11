import importlib.util
import json
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog

from opencv_dataflow import example_browser
from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Graph
from opencv_dataflow.example_browser import ExampleBrowser
from opencv_dataflow.example_notes import documented_examples, example_note


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _example(directory, relative):
    path = directory / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(Graph().to_dict()), encoding="utf-8")
    return path


def _catalog(folder, rows, name="PROJECT_NOTES.md"):
    (folder / name).write_text(
        "".join(f"| [Case](<{path}>) | {subject} | {purpose} |\n"
                for path, subject, purpose in rows),
        encoding="utf-8",
    )


def test_browse_filters_local_and_archived_examples_without_loading_graphs(app, tmp_path):
    root = tmp_path / "examples"
    good = _example(root, "applications/pcb/nominal.json")
    _example(root, "applications/pcb/offset.json").write_text("unparsed", encoding="utf-8")
    _example(root, "applications/dev/old.json")
    private = _example(root, "private/paint/project.json")
    local = _example(root, "applications/local/project.json")
    _catalog(root / "applications", (
        ("pcb/nominal.json", "U2 package", "Verify nominal placement."),
        ("pcb/offset.json", "U2 package", "Reject an 18 px offset."),
        ("dev/old.json", "Datum", "Reproduce an archived calibration."),
        ("absent.json", "Stale", "This link no longer exists."),
        ("../private/paint/project.json", "Escaping path", "Ignore this entry."),
    ))
    _catalog(root / "private", (("paint/project.json", "Panel", "Review coverage."),))
    _catalog(root, (("applications/local/project.json", "Solder link", "Review voids."),),
             "PROJECT_NOTES.local.md")

    browser = ExampleBrowser(tmp_path)
    try:
        assert browser.projects.topLevelItemCount() == 2
        browser.search.setText("U2 placement")
        assert browser.projects.topLevelItemCount() == 1
        assert "Verify nominal placement." in browser.details.toPlainText()
        browser.open_button.click()
        assert browser.result() == QDialog.DialogCode.Accepted
        assert browser.selected_path == good
        browser.search.setText("18 px")
        assert browser.projects.topLevelItemCount() == 1
        assert "Reject an 18 px offset." in browser.details.toPlainText()

        browser.search.clear()
        browser.archived.setChecked(True)
        assert browser.projects.topLevelItemCount() == 3
        browser.scope.setCurrentIndex(browser.scope.findData("local"))
        assert browser.projects.topLevelItemCount() == 2
        browser.search.setText("coverage")
        assert browser.projects.topLevelItemCount() == 1
        browser.accept()
        assert browser.selected_path == private
        browser.search.setText("voids")
        assert browser.projects.topLevelItemCount() == 1
        browser.accept()
        assert browser.selected_path == local
        browser.search.setText("no such note")
        assert not browser.open_button.isEnabled()
    finally:
        browser.close()


def test_browse_menu_opens_selected_project_through_editor(app, tmp_path, monkeypatch):
    root = tmp_path / "examples"
    path = _example(root, "demos/board/project.json")
    _catalog(root / "demos", (("board/project.json", "Blue board", "Review the contour."),))
    monkeypatch.setattr(example_browser, "default_examples_directory", lambda: root)
    window = MainWindow()
    confirms = []
    monkeypatch.setattr(window, "confirm_discard", lambda: confirms.append(1) or True)
    try:
        action = next(
            action for action in window.edit_actions if action.text() == "Browse examples…"
        )
        QTimer.singleShot(0, lambda: QApplication.activeModalWidget().reject())
        action.trigger()
        assert confirms == []
        assert window.path is None
        QTimer.singleShot(0, lambda: QApplication.activeModalWidget().open_button.click())
        action.trigger()
        assert confirms == [1]
        assert window.path == path
        assert "Blue board" in window.example_note.text()
        assert not window.dirty
    finally:
        window.close()


@pytest.mark.local_examples
def test_portable_example_staging_includes_the_single_bundled_note(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "build_windows_portable", root / "scripts/build_windows_portable.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "examples"
    module.copy_starter_example(root / "examples", target)
    project, = documented_examples(target)
    assert project.relative.as_posix() == "demos/starter_inspection/starter_inspection.json"
    assert example_note(project.path) == example_note(root / "examples" / project.relative)
    assert project.path.read_bytes() == (root / "examples" / project.relative).read_bytes()
    assert (target / "assets/showcase/visa-pcb2-0000.png").is_file()
    package = tmp_path / "runtime/Lib/site-packages/opencv_dataflow"
    monkeypatch.setattr(example_browser, "__file__", str(package / "example_browser.py"))
    monkeypatch.setattr(example_browser.sys, "executable", str(tmp_path / "runtime/pythonw.exe"))
    assert example_browser.default_examples_directory() == target
