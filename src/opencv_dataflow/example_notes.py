"""Read scoped Markdown notes beside the shipped example projects."""

import re
from html import unescape
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote


class ExampleNote(NamedTuple):
    subject: str
    purpose: str

    @classmethod
    def from_project(cls, value):
        if not isinstance(value, dict):
            return None
        subject, purpose = value.get("subject"), value.get("purpose")
        if not all(isinstance(text, str) and text.strip() for text in (subject, purpose)):
            return None
        return cls(subject.strip(), purpose.strip())


class CatalogExample(NamedTuple):
    path: Path
    relative: Path
    note: ExampleNote
    local: bool
    archived: bool


_ROW = re.compile(r"^\| \[[^\]]+\]\(<([^>]+)>\) \| ([^|]+) \| ([^|]+) \|$")
_NOTES_FILENAME = "PROJECT_NOTES.md"
_LOCAL_NOTES_FILENAME = "PROJECT_NOTES.local.md"
_ARCHIVE_FOLDERS = {"dev", ".local", "snapshots", "releases", "artifact_store"}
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
            local_notes = _notes_at(examples, _LOCAL_NOTES_FILENAME, cache)
            return local_notes.get(project.relative_to(examples).as_posix())
    return None


def example_query_terms(query):
    return query.replace("\\", "/").casefold().split()


def matches_example(terms, relative, note):
    if not terms:
        return True
    searchable = " ".join((relative.as_posix(), *(note or ()))).casefold()
    return all(term in searchable for term in terms)


def documented_examples(directory):
    """List existing projects from the notes without parsing or loading their graphs."""
    root = Path(directory).resolve()
    # Load the category catalogs first, then the checkout-wide and local fallbacks.
    catalogs = [
        *sorted(root.glob(f"*/{_NOTES_FILENAME}")),
        root / _NOTES_FILENAME,
        root / _LOCAL_NOTES_FILENAME,
    ]
    examples = {}
    for catalog in catalogs:
        if catalog.parent.resolve() != catalog.parent:
            continue
        for target, note in _read_notes(catalog.parent, catalog.name).items():
            path = catalog.parent / target
            if path in examples or not path.is_file() or path.resolve() != path:
                continue
            relative = path.relative_to(root)
            folders = {part.casefold() for part in relative.parts[:-1]}
            local = (
                relative.parts[0].casefold() == "private" or catalog.name == _LOCAL_NOTES_FILENAME
            )
            examples[path] = CatalogExample(
                path, relative, note, local, bool(folders & _ARCHIVE_FOLDERS),
            )
    return sorted(examples.values(), key=lambda example: example.relative.as_posix().casefold())
