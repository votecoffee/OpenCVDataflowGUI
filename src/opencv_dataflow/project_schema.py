"""Read-only compatibility upgrades for saved project definitions."""

import re
from dataclasses import dataclass

from .plugin_contracts import validate_contract_version

PROJECT_SCHEMA_VERSION = 1
BASE_PROJECT_SCHEMA_REVISION = 1
PLUGIN_CONTRACT_REVISION = 2
PROJECT_SCHEMA_REVISION = PLUGIN_CONTRACT_REVISION
TOOLBLOCK_VERSION = 1
PROMOTED_TOOLBLOCK_VERSION = 2
WIRED_TOOLBLOCK_VERSION = 3
MAX_TOOLBLOCK_DEPTH = 16
_NESTED_GRAPHS = {"core.toolblock": "toolblock", "flow.inspect_each": "inspection"}


@dataclass(frozen=True)
class ProjectMigration:
    scope: tuple[str, ...]
    from_revision: int
    to_revision: int
    restored_reason_inputs: tuple[str, ...]


def project_revision(data, location="Job"):
    if not isinstance(data, dict):
        raise ValueError(f"{location}: expected a project JSON object")
    version = data.get("schema_version")
    if type(version) is not int or version != PROJECT_SCHEMA_VERSION:
        raise ValueError(
            f"{location}: Unsupported project schema version {version!r}. "
            f"This application reads version {PROJECT_SCHEMA_VERSION}."
        )
    revision = data.get("schema_revision", 0)
    if type(revision) is not int or not 0 <= revision <= PROJECT_SCHEMA_REVISION:
        raise ValueError(
            f"{location}: Unsupported project schema revision {revision!r}. "
            f"This application reads revisions 0 through {PROJECT_SCHEMA_REVISION}."
        )
    return revision


def require_toolblock_version(data, location="ToolBlock"):
    version = data.get("toolblock_version") if isinstance(data, dict) else None
    if type(version) is not int or version not in (
        TOOLBLOCK_VERSION, PROMOTED_TOOLBLOCK_VERSION, WIRED_TOOLBLOCK_VERSION,
    ):
        raise ValueError(
            f"{location}: Unsupported ToolBlock definition version {version!r}. "
            f"This application reads versions {TOOLBLOCK_VERSION} "
            f"through {WIRED_TOOLBLOCK_VERSION}."
        )
    if version == TOOLBLOCK_VERSION and "parameter_bindings" in data:
        raise ValueError(f"{location}: Promoted parameters require ToolBlock version 2")
    if version >= PROMOTED_TOOLBLOCK_VERSION and (
        not isinstance(data.get("parameter_bindings"), dict) or not data["parameter_bindings"]
    ):
        raise ValueError(
            f"{location}: ToolBlock version {version} requires public parameter bindings"
        )
    if version < WIRED_TOOLBLOCK_VERSION and "parameter_inputs" in data:
        raise ValueError(f"{location}: Wired parameters require ToolBlock version 3")
    if version == WIRED_TOOLBLOCK_VERSION and (
        not isinstance(data.get("parameter_inputs"), list) or not data["parameter_inputs"]
    ):
        raise ValueError(f"{location}: ToolBlock version 3 requires a list of wired parameters")


def validate_toolblock_origin(data):
    if data is None:
        return None
    if (
        not isinstance(data, dict)
        or data.keys() != {"name", "revision", "sha256"}
        or not isinstance(data["name"], str)
        or not data["name"].strip()
        or len(data["name"]) > 120
        or type(data["revision"]) is not int
        or data["revision"] < 1
        or not isinstance(data["sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", data["sha256"])
    ):
        raise ValueError("Invalid ToolBlock library origin")
    return dict(data)


def required_project_revision(blocks):
    for item in blocks:
        if "plugin_contract" in item:
            return PLUGIN_CONTRACT_REVISION
        key = _NESTED_GRAPHS.get(item.get("type"))
        if key is not None and item[key]["graph"]["schema_revision"] >= PLUGIN_CONTRACT_REVISION:
            return PLUGIN_CONTRACT_REVISION
    return BASE_PROJECT_SCHEMA_REVISION


def required_plugin_contracts(data, scope=("Job",)):
    if data["schema_revision"] < PLUGIN_CONTRACT_REVISION:
        return
    for item in data["blocks"]:
        location = (*scope, str(item["id"]))
        if "plugin_contract" in item:
            label = " / ".join(location)
            yield label, item["type"], validate_contract_version(
                item["plugin_contract"], f"{label}: Saved plugin contract",
            )
        key = _NESTED_GRAPHS.get(item.get("type"))
        if key is not None:
            yield from required_plugin_contracts(item[key]["graph"], location)


def _upgrade_revision_zero(project):
    restored = []
    blocks = []
    for item in project["blocks"]:
        if (
            item.get("type") == "inspect.final_judgment"
            and item.get("exposed_inputs") == ["value", "passed"]
        ):
            item = {**item, "exposed_inputs": ["value", "passed", "reasons"]}
            restored.append(str(item["id"]))
        blocks.append(item)
    return {**project, "schema_revision": 1, "blocks": blocks}, tuple(restored)


_REVISION_UPGRADES = {0: _upgrade_revision_zero}


def migrate_project(project, *, depth=0):
    """Return a definition and its ordered upgrades without mutating the input."""
    migrations = []

    def visit(data, scope, level):
        location = " / ".join(("Job", *scope))
        if level > MAX_TOOLBLOCK_DEPTH:
            raise ValueError(f"{location}: ToolBlock nesting exceeds {MAX_TOOLBLOCK_DEPTH} levels")
        revision = project_revision(data, location)
        if (
            not isinstance(data.get("blocks"), list)
            or not all(isinstance(item, dict) for item in data["blocks"])
            or not isinstance(data.get("connections"), list)
        ):
            raise ValueError(f"{location}: expected a block list and a connection list")
        for current in range(revision, BASE_PROJECT_SCHEMA_REVISION):
            data, restored = _REVISION_UPGRADES[current](data)
            migrations.append(ProjectMigration(scope, current, current + 1, restored))

        blocks = data["blocks"]
        for index, item in enumerate(blocks):
            key = _NESTED_GRAPHS.get(item.get("type"))
            if key is None:
                continue
            child_scope = (*scope, str(item["id"]))
            definition = item.get(key)
            require_toolblock_version(definition, " / ".join(("Job", *child_scope)))
            child = definition.get("graph")
            migrated = visit(child, child_scope, level + 1)
            if migrated is not child:
                if blocks is data["blocks"]:
                    blocks = blocks.copy()
                blocks[index] = {**item, key: {**definition, "graph": migrated}}
        if blocks is not data["blocks"]:
            data = {**data, "blocks": blocks}
        current = data["schema_revision"]
        required = required_project_revision(blocks)
        if current < required:
            migrations.append(ProjectMigration(scope, current, required, ()))
            return {**data, "schema_revision": required}
        return data

    return visit(project, (), depth), tuple(migrations)
