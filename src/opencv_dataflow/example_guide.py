"""Render checked-in example guides and their local result images."""

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QImage,
    QImageReader,
    QPalette,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtWidgets import QTextBrowser

_IMAGES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
_TEXT = {".md", ".txt", ".json"}
_MAX_TEXT = 1024 * 1024
_MAX_IMAGE = 24 * 1024 * 1024
_MAX_PIXELS = 24_000_000


def find_example_guide(project, root):
    for directory in project.parents:
        if not directory.is_relative_to(root):
            break
        path = directory / "README.md"
        if path.is_file() and path.resolve().is_relative_to(root):
            return path.resolve()
    return None


class ExampleGuide(QTextBrowser):
    history_changed = Signal(bool)
    notice = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName("Example run and result guide")
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.anchorClicked.connect(self.follow_link)
        self.root = None
        self.project = None
        self.history = []
        self.current_path = None
        self.setPlainText("Select a project.")

    def set_example(self, root, project):
        if (root, project) == (self.root, self.project):
            return
        self.root, self.project = root, project
        guide = find_example_guide(project, root) if project is not None else None
        self.history = [guide] if guide else []
        self.render()

    def _local_target(self, url):
        if self.root is None:
            return None
        url = self.document().baseUrl().resolved(url)
        if not url.isLocalFile() or url.host():
            return None
        try:
            path = Path(url.toLocalFile()).resolve()
            if path.is_relative_to(self.root) and path.is_file():
                return path
        except (OSError, RuntimeError):
            pass
        return None

    def _read_image(self, path):
        try:
            if path.stat().st_size > _MAX_IMAGE:
                return QImage()
        except OSError:
            return QImage()
        reader = QImageReader(str(path))
        size = reader.size()
        if not size.isValid() or size.width() * size.height() > _MAX_PIXELS:
            return QImage()
        available = max(120, self.viewport().width() - 24)
        if size.width() > available:
            reader.setScaledSize(
                size.scaled(available, size.height(), Qt.AspectRatioMode.KeepAspectRatio)
            )
        return reader.read()

    def loadResource(self, kind, url):
        if kind == QTextDocument.ResourceType.ImageResource.value:
            path = self._local_target(url)
            if path is not None and path.suffix.casefold() in _IMAGES:
                return self._read_image(path)
            return QImage()
        return None

    def follow_link(self, url):
        target = self.document().baseUrl().resolved(url)
        if target.scheme().casefold() in {"https", "http"}:
            if not QDesktopServices.openUrl(target):
                self.notice.emit("Unable to open the link in your browser.")
            return
        path = self._local_target(target)
        if path is None or path.suffix.casefold() not in _TEXT | _IMAGES:
            self.notice.emit("This link has no preview in the examples folder.")
            return
        if path != self.current_path:
            self.history.append(path)
            self.render()
        if target.fragment():
            self.scrollToAnchor(target.fragment())

    def go_back(self):
        if len(self.history) > 1:
            self.history.pop()
            self.render()

    def render(self):
        self.history_changed.emit(len(self.history) > 1)
        self.current_path = self.history[-1] if self.history else None
        path = self.current_path
        self.notice.emit(path.name if len(self.history) > 1 else "")
        self.clear()
        self.document().setBaseUrl(QUrl())
        if path is None:
            self.setPlainText(
                "This example has no README guide." if self.project else "Select a project."
            )
            return
        url = QUrl.fromLocalFile(str(path))
        self.document().setBaseUrl(url)
        kind = path.suffix.casefold()
        if kind in _IMAGES:
            image = self._read_image(path)
            if image.isNull():
                self.setPlainText("This image could not be previewed.")
                return
            self.document().addResource(QTextDocument.ResourceType.ImageResource, url, image)
            self.textCursor().insertImage(url.toString())
            return
        try:
            if path.stat().st_size > _MAX_TEXT:
                self.setPlainText("This file is too large for the guide preview.")
                return
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            self.setPlainText("This guide could not be read.")
            return
        if kind == ".md":
            features = (QTextDocument.MarkdownFeature.MarkdownDialectGitHub
                        | QTextDocument.MarkdownFeature.MarkdownNoHTML)
            self.document().setMarkdown(text, features)
            self._format_links()
        else:
            self.setPlainText(text)

    def _format_links(self):
        document = self.document()
        ranges = []
        block = document.begin()
        while block.isValid():
            for fragment in block:
                fragment = fragment.fragment()
                if fragment.isValid() and fragment.charFormat().isAnchor():
                    ranges.append((fragment.position(), fragment.length()))
            block = block.next()
        background = self.viewport().palette().color(QPalette.ColorRole.Base)
        format_ = QTextCharFormat()
        format_.setForeground(QColor("#70d3e3" if background.lightness() < 128 else "#00558c"))
        cursor = QTextCursor(document)
        for position, length in ranges:
            cursor.setPosition(position)
            cursor.setPosition(position + length, QTextCursor.MoveMode.KeepAnchor)
            cursor.mergeCharFormat(format_)
