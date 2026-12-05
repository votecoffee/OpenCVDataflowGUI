"""Open3D component selection through saved mesh ports and explicit row maps."""

import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.mesh_io import read_mesh
from opencv_dataflow.meshes import TriangleMesh
from opencv_dataflow.open3d_mesh import Open3DMeshComponents
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

BASE = Path(__file__).resolve().parents[1] / "examples/Optional packages/Open3D/mesh_components"


@pytest.fixture
def native():
    return pytest.importorskip("open3d")


@pytest.mark.usefixtures("native")
@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_mesh_selection_and_independent_surface_measurement(profile):
    project = BASE / "remove_mesh_fragments.json"
    with closing(Graph.load(project, builtin_registry())) as graph:
        graph.set_run_profile(profile)
        graph.run()
        source = graph.blocks["source"].last_result.outputs["mesh"]
        block = graph.blocks["cleanup"]
        assert block_entry(block).path == ("Optional packages", "Open3D")
        result = block.last_result
        assert result is not None and result.passed, block.error
        assert bool(result.graphics) == (profile == "debug")
        outputs = result.outputs
        assert outputs["component_count"] == 3 and outputs["area"] == 200
        assert outputs["report"]["input_area"] == 206
        assert outputs["report"]["output_vertices"] == 4
        assert outputs["components"]["face_count"] == [2, 4, 1]
        assert outputs["components"]["first_input_face"] == [0, 2, 6]
        assert outputs["components"]["area"] == [200, 4, 2]
        assert outputs["components"]["retained"] == [True, False, False]
        assert outputs["index_map"] == {
            "input_face_component": [0, 0, 1, 1, 1, 1, 2],
            "source_face": [0, 1],
            "source_vertex": [0, 1, 2, 3],
        }
        mesh = outputs["mesh"]
        assert mesh.units == "mm" and mesh.frame == "fixture"
        for name in ("vertices", "normals", "colors", "texcoords"):
            np.testing.assert_array_equal(getattr(mesh, name), getattr(source, name)[:4])
        np.testing.assert_array_equal(mesh.faces, source.faces[:2])
        inspector = graph.blocks["inspect"]
        assert inspector.last_result.passed and inspector.last_result.outputs["area"] == 200
        assert inspector.last_result.outputs["report"]["face_components"] == 1


@pytest.mark.usefixtures("native")
@pytest.mark.parametrize(
    "mode,area,faces",
    [
        ("inspect", 206, 7),
        ("largest_area", 200, 2),
        ("largest_face_count", 4, 4),
        ("component_id", 2, 1),
    ],
)
def test_selection_modes_and_source_ticket(mode, area, faces):
    mesh = read_mesh(BASE / "assets/panel_with_debris.ply")
    ticket = TicketClock().issue("scan")
    block = Open3DMeshComponents(parameters={"selection": mode, "component_id": 2})
    result = block.execute({"mesh": ValuePacket(mesh, {"ticket": ticket})})
    assert result is not None and result.passed, block.error
    assert result.payloads["mesh"]["ticket"] == ticket
    assert result.outputs["area"] == area and len(result.outputs["mesh"].faces) == faces
    assert result.outputs["components"] is NO_VALUE and result.outputs["index_map"] is NO_VALUE
    if mode == "inspect":
        assert len(result.outputs["mesh"].vertices) == 12


@pytest.mark.usefixtures("native")
def test_empty_selection_reports_counts_without_a_mesh_emission():
    mesh = read_mesh(BASE / "assets/panel_with_debris.ply")
    block = Open3DMeshComponents()
    assert block.execute({"mesh": mesh}).passed
    block.parameters.update(selection="thresholds", minimum_area=201)
    rejected = block.execute({"mesh": mesh})
    assert rejected is not None and not rejected.passed
    assert rejected.outputs["mesh"] is NO_VALUE and rejected.outputs["area"] == 0
    assert rejected.outputs["component_count"] == 3
    assert rejected.outputs["report"]["status"] == "empty_selection"
    assert not block.current_emissions.get("mesh")
    block.parameters.update(selection="component_id", component_id=3)
    assert block.execute({"mesh": mesh}) is None
    assert "0 to 2" in block.error and not any(block.current_emissions.values())


def test_quadratic_adjacency_budget_is_checked_before_loading_open3d(monkeypatch):
    monkeypatch.setitem(sys.modules, "open3d", None)
    count = 2450
    vertices = [[0, 0, 0], [1, 0, 0]] + [[0, i + 1, 1] for i in range(count)]
    faces = [[0, 1, index + 2] for index in range(count)]
    block = Open3DMeshComponents()
    assert block.execute({"mesh": TriangleMesh(vertices, faces)}) is None
    assert "Mesh adjacency requires" in block.error
    assert not any(block.current_emissions.values())
