"""Rotating desktop recovery snapshots with independent project path context."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .core import Graph
from .diagnostics import exception_message
from .project_io import write_project_text

RECOVERY_FILTER = "Dataflow recovery files (*.recovery.json)"
_RECOVERY_NAME = re.compile(r"(?P<key>.+-[0-9a-f]{32})-(?P<slot>[01])\.recovery\.json")


@dataclass(frozen=True)
class RecoveredProject:
    graph: Graph
    source: Path | None
    snapshot: Path


class ProjectRecovery:
    """Own two rotating files for one editor document."""

    def __init__(self, directory, source=None):
        self.directory = Path(directory).resolve()
        self.source = Path(source).resolve() if source is not None else None
        title = re.sub(r"[^\w.-]", "_", self.source.stem)[:40] if self.source else ""
        key = f"{title.strip('.') or 'Untitled'}-{uuid4().hex}"
        self._paths = tuple(self.directory / f"{key}-{slot}.recovery.json" for slot in range(2))
        self._next_slot = 0

    def write(self, graph):
        data = {
            "recovery_version": 1,
            "source": str(self.source) if self.source is not None else None,
            "project_dir": str(graph.project_dir) if graph.project_dir is not None else None,
            "project": graph.to_dict(),
        }
        content = json.dumps(data, indent=2, allow_nan=False) + "\n"
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._paths[self._next_slot]
        write_project_text(path, content)
        self._next_slot = 1 - self._next_slot
        return path

    def clear(self, preserve=None):
        if preserve in self._paths:
            return
        for path in self._paths:
            path.unlink(missing_ok=True)


def _optional_path(value):
    if value is None:
        return None
    if isinstance(value, str) and "\0" not in value and Path(value).is_absolute():
        return Path(value)
    raise ValueError("Recovery paths must be absolute")


def _read_snapshot(path, registry):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("recovery_version") != 1:
        raise ValueError("Unsupported Dataflow recovery format")
    if not isinstance(data.get("project"), dict) or not {"source", "project_dir"} <= data.keys():
        raise ValueError("Recovery snapshot has incomplete project or path context")
    source = _optional_path(data["source"])
    directory = _optional_path(data["project_dir"])
    graph = Graph.from_dict(data["project"], registry, project_dir=directory)
    return RecoveredProject(graph, source, path)


def recover_project(path, registry):
    """Open the chosen snapshot, falling back to its paired generation if needed."""
    path = Path(path).resolve()
    try:
        return _read_snapshot(path, registry)
    except (Exception, SystemExit) as original:
        match = _RECOVERY_NAME.fullmatch(path.name)
        if match is not None:
            slot = 1 - int(match["slot"])
            alternate = path.with_name(f"{match['key']}-{slot}.recovery.json")
            if alternate.is_file():
                try:
                    return _read_snapshot(alternate, registry)
                except (Exception, SystemExit) as fallback:
                    raise ValueError(
                        f"{path.name}: {exception_message(original)}\n"
                        f"{alternate.name}: {exception_message(fallback)}"
                    ) from fallback
        raise ValueError(f"{path.name}: {exception_message(original)}") from original
