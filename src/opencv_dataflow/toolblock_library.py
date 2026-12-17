"""Versioned, file-backed ToolBlock snapshots shared across projects."""

import errno
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .project_assets import digest
from .project_io import write_project_text
from .project_paths import rebase_project_paths
from .project_schema import validate_toolblock_origin
from .toolblocks import ToolBlock

_MANIFEST = "library.json"
_DEFINITION = "toolblock.json"
_FAMILY = re.compile(r"[a-f0-9]{32}")
_REVISION = re.compile(r"[1-9][0-9]{0,8}")
_SHA256 = re.compile(r"[a-f0-9]{64}")


def _family(name):
    return hashlib.sha256(name.casefold().encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class LibraryRevision:
    name: str
    revision: int
    sha256: str
    asset_hashes: dict[str, str]

    @property
    def key(self):
        return f"{_family(self.name)}/{self.revision}"

    @property
    def origin(self):
        return {"name": self.name, "revision": self.revision, "sha256": self.sha256}


class ToolBlockLibrary:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()

    def _read(self, directory):
        if directory.resolve() != directory:
            raise ValueError("Linked revision directories are unsupported")
        path = directory / _MANIFEST
        if path.resolve() != path:
            raise ValueError("Library manifest must be inside its revision")
        data = json.loads(path.read_bytes())
        if (
            not isinstance(data, dict)
            or data.keys() != {"schema_version", "name", "revision", "sha256", "assets"}
            or type(data["schema_version"]) is not int
            or data["schema_version"] != 1
            or not isinstance(data["assets"], dict)
        ):
            raise ValueError("Unsupported ToolBlock library manifest")
        assets = data["assets"]
        if not all(
            isinstance(value, str) and _SHA256.fullmatch(value) for value in assets.values()
        ):
            raise ValueError("Invalid library asset checksum")
        origin = validate_toolblock_origin({k: data[k] for k in ("name", "revision", "sha256")})
        entry = LibraryRevision(asset_hashes=assets, **origin)
        if directory != self.root / entry.key:
            raise ValueError("Library identity differs from its revision folder")
        return entry

    def scan(self):
        entries, unavailable = [], []
        if not self.root.exists():
            return entries, unavailable
        for family in sorted(self.root.iterdir()):
            if not family.is_dir() or not _FAMILY.fullmatch(family.name):
                continue
            try:
                if family.resolve() != family:
                    raise ValueError("linked library folder")
                directories = sorted(family.iterdir())
            except (ValueError, OSError) as exc:
                unavailable.append(f"{family.name}: {exc}")
                continue
            for directory in directories:
                if not _REVISION.fullmatch(directory.name):
                    continue
                try:
                    entries.append(self._read(directory))
                except (ValueError, OSError) as exc:
                    key = directory.relative_to(self.root).as_posix()
                    unavailable.append(f"{key}: {exc}")
        entries.sort(key=lambda entry: (entry.name.casefold(), -entry.revision))
        return entries, unavailable

    def publish(self, name, block, registry):
        name = name.strip()
        if not name or len(name) > 120:
            raise ValueError("Enter a library name of 1–120 characters")
        family = self.root / _family(name)
        family.mkdir(parents=True, exist_ok=True)
        if family.resolve() != family:
            raise ValueError("Linked library folders are unsupported")
        definition = block.definition()
        snapshot = ToolBlock.from_definition(
            definition, registry, project_dir=block.graph.project_dir,
        )
        try:
            with TemporaryDirectory(prefix=".incoming-", dir=family) as temporary:
                stage = Path(temporary)
                definition_path = stage / _DEFINITION
                with rebase_project_paths(
                    snapshot.graph, stage, definition_path, require_source=True,
                    absolute_links=True,
                ):
                    definition_path.write_text(
                        json.dumps(snapshot.definition(), indent=2, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                if (stage / _MANIFEST).exists():
                    raise ValueError("A ToolBlock asset conflicts with the library manifest")
                assets = {
                    path.relative_to(stage).as_posix(): digest(path)
                    for path in sorted(stage.rglob("*"))
                    if path.is_file() and path != definition_path
                }
                return self._publish_revision(family, stage, name, digest(definition_path), assets)
        finally:
            snapshot.close()

    def _publish_revision(self, family, stage, name, checksum, assets):
        revision = 1 + max(
            (int(p.name) for p in family.iterdir() if _REVISION.fullmatch(p.name)), default=0,
        )
        while _REVISION.fullmatch(str(revision)):
            entry = LibraryRevision(name, revision, checksum, assets)
            manifest = {"schema_version": 1, **entry.origin, "assets": assets}
            write_project_text(stage / _MANIFEST, json.dumps(manifest, indent=2) + "\n")
            target = family / str(revision)
            try:
                stage.rename(target)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not target.is_dir():
                    raise
                # Another writer published this revision while we prepared it.
                revision += 1
            else:
                return entry
        raise ValueError("ToolBlock library revision limit reached")

    def instantiate(self, entry, registry):
        directory = self.root / entry.key
        if self._read(directory) != entry:
            raise ValueError("Library entry changed; refresh the saved library")
        definition = self._revision_file(directory, _DEFINITION).read_bytes()
        if hashlib.sha256(definition).hexdigest() != entry.sha256:
            raise ValueError("ToolBlock library definition checksum differs")
        for relative, expected in entry.asset_hashes.items():
            if relative in (_DEFINITION, _MANIFEST):
                raise ValueError("Library asset conflicts with a reserved filename")
            if digest(self._revision_file(directory, relative)) != expected:
                raise ValueError(f"Library asset checksum differs: {relative}")
        return ToolBlock.from_definition(
            json.loads(definition), registry, project_dir=directory, library_origin=entry.origin,
        )

    def insert(self, entry, registry, graph, *, project_path=None):
        block = self.instantiate(entry, registry)
        try:
            if graph.project_dir == block.graph.project_dir:
                raise ValueError("Use a destination project outside the saved library revision")
            reserved = Path(project_path).resolve() if project_path is not None else None
            with rebase_project_paths(
                block.graph, graph.project_dir, reserved, expected_assets=entry.asset_hashes,
            ):
                graph.add(block)
        except BaseException:
            if graph.blocks.get(block.id) is block:
                graph.remove(block.id)
            block._close_safely()
            raise
        return block

    @staticmethod
    def _revision_file(directory, relative):
        route = Path(relative)
        path = directory / route
        if (
            route.anchor or ".." in route.parts or ":" in relative
            or path.resolve() != path or not path.is_file()
        ):
            raise ValueError(f"Library file is missing or outside the revision: {relative}")
        return path
