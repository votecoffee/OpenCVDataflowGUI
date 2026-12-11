"""Browse example project notes before opening a graph."""

import sys
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .example_guide import ExampleGuide
from .example_notes import documented_examples, example_query_terms, matches_example


def default_examples_directory():
    roots = (
        Path(__file__).resolve().parents[2],
        Path(sys.executable).resolve().parent.parent,
        Path.cwd(),
    )
    return next((root / "examples" for root in roots if (root / "examples").is_dir()), None)


def _label(value):
    text = value.replace("_", " ").replace("-", " ")
    return text[:1].upper() + text[1:]


def _project_title(relative):
    parent = relative.parent.name
    stem = relative.stem
    if not parent or stem.casefold() in {parent.casefold(), "project"}:
        return _label(parent or stem)
    return f"{_label(parent)} · {_label(stem)}"


def _category(relative):
    parts = relative.parts[:-1]
    if not parts:
        return "Examples"
    if parts[0] == "Simple Plugins" and len(parts) > 1:
        return _label(parts[1])
    if parts[0] == "private":
        return "Private"
    return parts[0]


class ExampleBrowser(QDialog):
    COPY_RESULT = 2

    def __init__(self, directory=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Browse examples")
        self.resize(1000, 590)
        self.directory = None
        self.examples = []
        self.selected_example = None
        self.current_example = None

        layout = QVBoxLayout(self)
        folder_row = QHBoxLayout()
        self.folder_path = QLabel()
        self.folder_path.setTextFormat(Qt.TextFormat.PlainText)
        self.folder_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        folder_row.addWidget(self.folder_path, stretch=1)
        choose = QPushButton("Examples folder…")
        choose.clicked.connect(self.choose_folder)
        folder_row.addWidget(choose)
        layout.addLayout(folder_row)

        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setAccessibleName("Search examples")
        self.search.setPlaceholderText("Search project, inspection subject or expected result")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.refresh_results)
        self.search.returnPressed.connect(self.accept)
        filters.addWidget(self.search, stretch=1)
        self.scope = QComboBox()
        self.scope.setAccessibleName("Example scope")
        for label, value in (
            ("Public examples", "public"), ("Private and local", "local"), ("All examples", "all"),
        ):
            self.scope.addItem(label, value)
        self.scope.currentIndexChanged.connect(self.refresh_results)
        filters.addWidget(self.scope)
        self.archived = QCheckBox("Include archives")
        self.archived.toggled.connect(self.refresh_results)
        filters.addWidget(self.archived)
        layout.addLayout(filters)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.projects = QTreeWidget()
        self.projects.setRootIsDecorated(False)
        self.projects.setUniformRowHeights(True)
        self.projects.setHeaderLabels(("Project", "Category"))
        header = self.projects.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.projects.currentItemChanged.connect(self.show_note)
        self.projects.itemDoubleClicked.connect(lambda *_: self.accept())
        split.addWidget(self.projects)

        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("Inspection subject and expected result")
        self.tabs = QTabWidget()
        self.tabs.addTab(self.details, "Inspection")
        guide_tab = QWidget()
        guide_layout = QVBoxLayout(guide_tab)
        guide_layout.setContentsMargins(0, 0, 0, 0)
        self.guide = ExampleGuide()
        guide_layout.addWidget(self.guide, stretch=1)
        back = QPushButton("Back")
        back.setEnabled(False)
        back.clicked.connect(self.guide.go_back)
        self.guide.history_changed.connect(back.setEnabled)
        self.guide_status = QLabel()
        self.guide_status.setWordWrap(True)
        self.guide.notice.connect(self.guide_status.setText)
        navigation = QHBoxLayout()
        navigation.addWidget(back)
        navigation.addWidget(self.guide_status, stretch=1)
        guide_layout.addLayout(navigation)
        self.guide_tab = self.tabs.addTab(guide_tab, "Guide")
        self.tabs.currentChanged.connect(self.refresh_guide)
        split.addWidget(self.tabs)
        split.setSizes([530, 430])
        layout.addWidget(split, stretch=1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.open_button = buttons.button(QDialogButtonBox.StandardButton.Open)
        self.copy_button = buttons.addButton(
            "Open as copy…", QDialogButtonBox.ButtonRole.ActionRole,
        )
        self.copy_button.setToolTip("Save an editable project at a new location and open it.")
        self.copy_button.clicked.connect(lambda: self._choose(self.COPY_RESULT))
        footer = QHBoxLayout()
        self.status = QLabel()
        footer.addWidget(self.status, stretch=1)
        footer.addWidget(buttons)
        layout.addLayout(footer)
        self.set_directory(directory or default_examples_directory())
        self.search.setFocus()

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Choose examples folder", str(self.directory or ""),
        )
        if folder:
            self.set_directory(folder)

    def set_directory(self, directory):
        self.directory = Path(directory).resolve() if directory is not None else None
        if self.directory is not None and (self.directory / "examples").is_dir():
            self.directory /= "examples"
        self.folder_path.setText(
            str(self.directory) if self.directory else "Choose an examples folder"
        )
        self.examples = documented_examples(self.directory) if self.directory else []
        self.refresh_results()

    def refresh_results(self):
        terms = example_query_terms(self.search.text())
        scope = self.scope.currentData()
        include_archived = self.archived.isChecked()
        current = self.projects.currentItem()
        previous = current.data(0, Qt.ItemDataRole.UserRole).path if current else None
        items = []
        selected = None
        for example in self.examples:
            if (example.archived and not include_archived) or (
                scope != "all" and example.local != (scope == "local")
            ):
                continue
            if not matches_example(terms, example.relative, example.note):
                continue
            title = _project_title(example.relative)
            if example.archived:
                title += " (archived)"
            item = QTreeWidgetItem((title, _category(example.relative)))
            item.setData(0, Qt.ItemDataRole.UserRole, example)
            item.setToolTip(0, example.relative.as_posix())
            items.append(item)
            if example.path == previous:
                selected = item
        with QSignalBlocker(self.projects):
            self.projects.clear()
            self.projects.addTopLevelItems(items)
            if items:
                self.projects.setCurrentItem(selected or items[0])
        self.show_note(self.projects.currentItem())
        if items:
            self.status.setText(f"{len(items):,} " + ("project" if len(items) == 1 else "projects"))
        else:
            self.status.setText(
                "No matching projects" if self.examples else "No documented projects in this folder"
            )

    def show_note(self, item, previous=None):
        self.open_button.setEnabled(item is not None)
        self.copy_button.setEnabled(item is not None)
        self.current_example = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        self.refresh_guide()
        if item is None:
            self.details.clear()
            return
        example = self.current_example
        self.details.setPlainText(
            f"Inspects or measures\n{example.note.subject}\n\n"
            f"Purpose and expected result\n{example.note.purpose}\n\n"
            f"Project file\n{example.relative.as_posix()}"
        )

    def refresh_guide(self, index=None):
        if self.tabs.currentIndex() != self.guide_tab:
            return
        path = self.current_example.path if self.current_example else None
        self.guide.set_example(self.directory, path)

    @property
    def selected_path(self):
        return self.selected_example.path if self.selected_example is not None else None

    def accept(self):
        self._choose(QDialog.DialogCode.Accepted)

    def _choose(self, result):
        item = self.projects.currentItem()
        if item is not None:
            self.selected_example = item.data(0, Qt.ItemDataRole.UserRole)
            self.done(result)
