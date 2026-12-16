"""Bounded, session-local history of saved-project editor state."""

import json
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256

from .parallel_inspection import ParallelInspect
from .toolblocks import ToolBlock
from .visual_style import DEFAULT_NODE_SIZE

HISTORY_STATES = 51
HISTORY_BYTES = 32 * 1024 * 1024


def graph_definitions(project, path=()):
    yield path, project
    for item in project["blocks"]:
        key = {"core.toolblock": "toolblock", "flow.inspect_each": "inspection"}.get(item["type"])
        if key:
            yield from graph_definitions(item[key]["graph"], (*path, item["id"]))


def graph_scopes(graph, path=()):
    yield path, graph
    for block in graph.blocks.values():
        if isinstance(block, (ToolBlock, ParallelInspect)):
            yield from graph_scopes(block.graph, (*path, block.id))


def viewports(graph):
    return {path: scope.viewport for path, scope in graph_scopes(graph) if scope.viewport}


@dataclass(frozen=True)
class EditorState:
    content: bytes
    views: dict

    @cached_property
    def fingerprint(self):
        return sha256(self.content).digest()

    @classmethod
    def capture(cls, graph):
        project = graph.to_dict()
        views = {}
        for path, definition in graph_definitions(project):
            if viewport := definition.pop("viewport", None):
                views[path] = viewport
        content = json.dumps(project, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return cls(content, views)


class EditorHistory:
    def __init__(self, state, *, clean=True):
        self.states = [state]
        self.index = 0
        self.saved_content = state.fingerprint if clean else None
        self.saved_views = dict(state.views) if clean else {}

    @property
    def current(self):
        return self.states[self.index]

    def adjacent(self, direction):
        index = self.index + direction
        return self.states[index] if 0 <= index < len(self.states) else None

    def record(self, state):
        if self.current.content == state.content:
            return
        del self.states[self.index + 1:]
        self.states.append(state)
        total = sum(len(entry.content) for entry in self.states)
        while len(self.states) > 1 and (len(self.states) > HISTORY_STATES or total > HISTORY_BYTES):
            total -= len(self.states.pop(0).content)
        self.index = len(self.states) - 1

    def mark_saved(self, state):
        self.record(state)
        self.saved_content = state.fingerprint
        self.saved_views = dict(state.views)

    def is_saved(self, graph):
        return (
            self.saved_content == self.current.fingerprint and self.saved_views == viewports(graph)
        )


def take_presentation(definition):
    groups = definition.pop("groups", [])
    attributes = {}
    for item in definition["blocks"]:
        fields = {
            "position": item.pop("position"),
            "node_size": item.pop("node_size", DEFAULT_NODE_SIZE),
            "description": item.pop("description", ""),
            "documentation": item.pop("documentation", ""),
            "thumbnail": item.pop("thumbnail"),
            "preview_output": item.pop("preview_output"),
        }
        if item["type"] == "layout.comment":
            fields["name"] = item.pop("name")
        attributes[item["id"]] = fields
    return groups, attributes


def restore_presentation(graph, previous, target):
    """Restore visual-only edits in place, keeping results and services alive."""
    current = json.loads(previous.content)
    candidate = json.loads(target.content)
    for _, definition in graph_definitions(current):
        take_presentation(definition)
    presentation = {
        path: take_presentation(definition) for path, definition in graph_definitions(candidate)
    }
    if current != candidate:
        return False
    for path, scope in graph_scopes(graph):
        scope.groups, attributes = presentation[path]
        for key, fields in attributes.items():
            for name, value in fields.items():
                setattr(scope.blocks[key], name, value)
    return True


def restore_viewports(graph, target, current):
    for path, scope in graph_scopes(graph):
        scope.viewport = current.get(path, target.views.get(path, {}))
