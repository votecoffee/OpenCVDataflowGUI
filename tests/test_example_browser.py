import importlib.util
import json
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QImage, QTextDocument
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

from opencv_dataflow import example_browser
from opencv_dataflow.app import MainWindow
from opencv_dataflow.core import Block, Graph
from opencv_dataflow.example_browser import ExampleBrowser
from opencv_dataflow.example_guide import ExampleGuide
from opencv_dataflow.example_notes import ExampleNote, documented_examples, example_note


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


class _CopyAssets(Block):
    type_id = "test.example_copy_assets"
    defaults = {"recipe_path": "recipes/model.bin", "sample": "sample.png"}
    project_path_parameters = ("sample",)


def test_browse_can_open_an_editable_copy_with_a_persisted_note(app, tmp_path, monkeypatch):
    root = tmp_path / "examples"
    source = root / "demos/board/project.json"
    recipe = source.parent / "recipes/model.bin"
    recipe.parent.mkdir(parents=True)
    recipe.write_bytes(b"sealed model")
    sample = source.parent / "sample.png"
    sample.write_bytes(b"sample bytes used as a reference")
    graph = Graph()
    graph.add(_CopyAssets(block_id="locator"))
    graph.save(source)
    original = source.read_bytes()
    note = ExampleNote("Blue board", "Review the contour.")
    _catalog(root / "demos", (("board/project.json", *note),))
    monkeypatch.setattr(example_browser, "default_examples_directory", lambda: root)
    destination = tmp_path / "work"
    destination.mkdir()
    saved = destination / "board-copy.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(saved), ""))
    window = MainWindow()
    window.registry.register(_CopyAssets)
    try:
        QTimer.singleShot(0, lambda: QApplication.activeModalWidget().copy_button.click())
        window.browse_examples()
        assert window.path == saved and not window.dirty
        assert source.read_bytes() == original
        assert (destination / "recipes/model.bin").read_bytes() == recipe.read_bytes()
        copied_sample = window.root_graph.blocks["locator"].parameters["sample"]
        assert (destination / copied_sample).resolve() == sample
        assert window.root_graph.example_note == note
        window.open_path(saved)
        assert "Review the contour." in window.example_note.text()
        assert window.root_graph.example_note == note
        assert not window.root_graph.program_status()["started"]
    finally:
        window.close()


def test_open_as_copy_respects_cancellation_and_existing_files(app, tmp_path, monkeypatch):
    root = tmp_path / "examples"
    source = _example(root, "demos/board/project.json")
    _catalog(root / "demos", (("board/project.json", "Board", "Review the contour."),))
    example, = documented_examples(root)
    original = source.read_bytes()
    existing = tmp_path / "kept.json"
    existing.write_bytes(b"keep this file")
    window = MainWindow()
    window.open_path(source)
    warnings = []
    confirms = []
    monkeypatch.setattr(window, "warn", warnings.append)
    monkeypatch.setattr(window, "confirm_discard", lambda: confirms.append(1) or False)
    try:
        for path in ("", str(source), str(existing), str(tmp_path / "cancelled.json")):
            monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (path, ""))
            window.open_example_copy(example)
        assert confirms == [1]
        assert len(warnings) == 2
        assert all("new filename" in warning for warning in warnings)
        assert window.path == source
        assert source.read_bytes() == original
        assert existing.read_bytes() == b"keep this file"
        assert not (tmp_path / "cancelled.json").exists()
    finally:
        window.close()


def test_guide_tab_uses_the_nearest_readme_and_previews_linked_results(app, tmp_path):
    root = tmp_path / "examples"
    project = _example(root, "demos/part/project.json")
    (root / "demos/README.md").write_text("# Category guide\n", encoding="utf-8")
    guide_file = project.with_name("README.md")
    guide_file.write_text(
        "# Assess part placement\n\n"
        "Press **Run once** and inspect the edge overlay.\n\n"
        "![Inline preview](fit.png)\n\n"
        "[View the result](fit.png)\n",
        encoding="utf-8",
    )
    image = QImage(28, 14, QImage.Format.Format_RGB32)
    image.fill(QColor("green"))
    assert image.save(str(project.with_name("fit.png")))
    _catalog(root / "demos", (("part/project.json", "Part", "Review the edge overlay."),))
    browser = ExampleBrowser(root)
    try:
        assert browser.guide.current_path is None
        browser.tabs.setCurrentIndex(browser.guide_tab)
        assert browser.guide.current_path == guide_file
        assert "Press Run once" in browser.guide.toPlainText()
        resource = browser.guide.document().resource(
            QTextDocument.ResourceType.ImageResource.value, QUrl("fit.png")
        )
        assert resource.pixelColor(0, 0) == QColor("green")
        browser.guide.follow_link(QUrl("fit.png"))
        assert browser.guide.current_path == project.with_name("fit.png")
        browser.guide.go_back()
        assert browser.guide.current_path == guide_file
        assert "Assess part placement" in browser.guide.toPlainText()
    finally:
        browser.close()


def test_guide_image_resources_are_local_and_external_links_require_a_click(
    app, tmp_path, monkeypatch
):
    root = tmp_path / "examples"
    first = _example(root, "demos/first/project.json")
    second = _example(root, "demos/second/project.json")
    outside = tmp_path / "outside.png"
    image = QImage(16, 16, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    assert image.save(str(outside))
    for project, color in ((first, "red"), (second, "blue")):
        image.fill(QColor(color))
        assert image.save(str(project.with_name("same.png")))
        project.with_name("README.md").write_text(
            "# Guide\n\n![Local](same.png) "
            "![Outside](../../../outside.png) ![Remote](https://example.com/pixel.png)\n",
            encoding="utf-8",
        )
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    guide = ExampleGuide()
    resource_type = QTextDocument.ResourceType.ImageResource.value
    try:
        guide.set_example(root, first)
        assert guide.document().resource(resource_type, QUrl("same.png")).pixelColor(0, 0) == (
            QColor("red")
        )
        guide.set_example(root, second)
        assert guide.document().resource(resource_type, QUrl("same.png")).pixelColor(0, 0) == (
            QColor("blue")
        )
        assert guide.loadResource(resource_type, QUrl.fromLocalFile(str(outside))).isNull()
        remote = QUrl("https://example.com/pixel.png")
        assert guide.loadResource(resource_type, remote).isNull()
        assert not opened
        guide.follow_link(QUrl.fromLocalFile(str(outside)))
        assert guide.current_path == second.with_name("README.md")
        guide.follow_link(remote)
        assert opened == [remote]
    finally:
        guide.close()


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
