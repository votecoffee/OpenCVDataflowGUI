"""Read scoped Markdown notes beside the shipped example projects."""

import re
from html import unescape
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote


class ExampleNote(NamedTuple):
    subject: str
    purpose: str


_ROW = re.compile(r"^\| \[[^\]]+\]\(<([^>]+)>\) \| ([^|]+) \| ([^|]+) \|$")
_NOTES_FILENAME = "PROJECT_NOTES.md"
_MAX_NOTE_FILE_BYTES = 2 * 1024 * 1024


def _read_notes(folder, filename=_NOTES_FILENAME):
    path = folder / filename
    try:
        if path.resolve().parent != folder or path.stat().st_size > _MAX_NOTE_FILE_BYTES:
            return {}
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, RuntimeError):
        return {}
    notes = {}
    for line in text.splitlines():
        match = _ROW.fullmatch(line)
        if match is None:
            continue
        indexed_path, subject, purpose = match.groups()
        relative = Path(unquote(indexed_path))
        if relative.anchor or ".." in relative.parts or relative.suffix.casefold() != ".json":
            continue
        note = ExampleNote(unescape(subject).strip(), unescape(purpose).strip())
        if all(note):
            notes[relative.as_posix()] = note
    return notes


def _notes_at(folder, filename, cache):
    if cache is None:
        return _read_notes(folder, filename)
    catalog = folder / filename
    if catalog not in cache:
        cache[catalog] = _read_notes(folder, filename)
    return cache[catalog]


def example_note(project, cache=None):
    """Find a project-specific note without modifying or interpreting its graph."""
    project = Path(project).resolve()
    for folder in project.parents:
        if folder.name.casefold() == "examples":
            break
    else:
        return None
    examples = folder
    for folder in project.parents:
        notes = _notes_at(folder, _NOTES_FILENAME, cache)
        note = notes.get(project.relative_to(folder).as_posix())
        if note is not None:
            return note
        if folder == examples:
            local_notes = _notes_at(examples, "PROJECT_NOTES.local.md", cache)
            return local_notes.get(project.relative_to(examples).as_posix())
    return None
