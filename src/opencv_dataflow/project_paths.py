"""Preserve declared project-relative input references when a program is saved elsewhere."""

import copy
import os
from contextlib import contextmanager
from pathlib import Path

from .project_assets import AssetCopies

STANDARD_FIELDS = ("path", "paths", "image_paths", "directory", "icc_path")


def relocated(value, original, destination):
    if isinstance(value, list):
        return [relocated(item, original, destination) for item in value]
    if not isinstance(value, str) or not value or "://" in value or Path(value).is_absolute():
        return value
    if original is None:
        raise ValueError("Save the source project before publishing its relative references")
    target = os.path.abspath(original / value)
    if destination is None:
        return target
    try:
        return os.path.relpath(target, destination)
    except ValueError:  # Different Windows drives cannot share a relative path.
        return target


@contextmanager
def rebase_project_paths(
    graph, destination, project_path=None, *,
    require_source=False, absolute_links=False, expected_assets=None,
):
    """Stage references for another project or an unsaved graph."""
    from .core import Graph

    destination = Path(destination).resolve() if destination is not None else None
    reference_destination = None if absolute_links else destination
    snapshots, visited = [], set()
    assets = AssetCopies(destination, project_path) if destination is not None else None

    def copy_asset(original, relative):
        if original is None:
            raise ValueError("Save the source project before publishing its assets")
        if assets is None:
            raise ValueError("Save the destination project before adding a ToolBlock with assets")
        assets.copy(original, relative)

    def visit(current):
        if id(current) in visited:
            return
        visited.add(id(current))
        original = Path(current.project_dir) if current.project_dir is not None else None
        moving = original != destination and (original is not None or require_source)
        for block in current.blocks.values():
            if moving:
                for relative in block.project_assets():
                    copy_asset(original, relative)
                fields = set(block.project_path_parameters) - set(block.project_asset_parameters)
                if (
                    block.type_id != "core.toolblock"
                    and block.parameters.get("path_base") == "project"
                    and block.block_type != "Output"
                ):
                    fields.update(STANDARD_FIELDS)
                parameters = copy.deepcopy(block.parameters)
                for field in fields & parameters.keys():
                    parameters[field] = relocated(
                        parameters[field], original, reference_destination
                    )
                if parameters != block.parameters:
                    snapshots.append((block, "parameters", block.parameters))
                    block.parameters = parameters
            nested = getattr(block, "graph", None)
            if isinstance(nested, Graph):
                visit(nested)
        if moving:
            for relative in current.program["assets"]:
                copy_asset(original, relative)
        if moving and current.validation_sets:
            manifests = copy.deepcopy(current.validation_sets)
            for manifest in manifests:
                for case in manifest["cases"]:
                    case["path"] = relocated(case["path"], original, reference_destination)
            if manifests != current.validation_sets:
                snapshots.append((current, "validation_sets", current.validation_sets))
                current.validation_sets = manifests

    try:
        visit(graph)
        if expected_assets is not None:
            copied = (
                {
                    os.path.normcase(str(path.relative_to(destination))): sha
                    for path, sha in assets.seen.items()
                }
                if assets is not None else {}
            )
            expected = {os.path.normcase(path): sha for path, sha in expected_assets.items()}
            if copied != expected:
                raise ValueError("ToolBlock library assets differ from the published revision")
        yield
    except BaseException:
        for owner, field, value in reversed(snapshots):
            setattr(owner, field, value)
        if assets is not None:
            assets.rollback()
        raise
