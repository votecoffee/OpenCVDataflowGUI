"""Verify native winding repair and preservation of host mesh attributes."""

import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.meshes import TriangleMesh
from opencv_dataflow.open3d_mesh_repair import Open3DMeshRepair
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/Optional packages/Open3D/mesh_repair/repair_box.json"
)


@pytest.fixture
def native():
    return pytest.importorskip("open3d")


@pytest.mark.usefixtures("native")
@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_repair_recovers_a_closed_box_with_known_area_and_volume(profile):
    with closing(Graph.load(PROJECT, builtin_registry())) as graph:
        graph.set_run_profile(profile)
        graph.run()
        source = graph.blocks["source"].last_result.outputs["mesh"]
        block = graph.blocks["repair"]
        assert block_entry(block).path == ("Optional packages", "Open3D")
        result = block.last_result
        assert result is not None and result.passed, block.error
        report = result.outputs["report"]
        assert (report["input_faces"], report["output_faces"]) == (15, 12)
        assert (report["input_vertices"], report["output_vertices"]) == (10, 8)
        assert report["removed_small_faces"] == 1 and report["removed_duplicate_faces"] == 2
        assert report["flipped_faces"] == 1 and report["winding"] == "consistent"
        assert bool(result.graphics) == (profile == "debug")
        assert result.outputs["index_map"] == {
            "source_face": list(range(12)),
            "source_vertex": list(range(8)),
            "flipped_source_face": [6],
        }
        mesh = result.outputs["mesh"]
        assert (mesh.units, mesh.frame) == ("mm", "fixture")
        for name in ("vertices", "colors", "texcoords"):
            np.testing.assert_array_equal(getattr(mesh, name), getattr(source, name)[:8])
        assert source.normals is None
        np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1, atol=1e-6)
        assert (np.sum((mesh.vertices - [2, 1.5, 1]) * mesh.normals, axis=1) > 0).all()
        inspector = graph.blocks["verify"].last_result
        assert inspector is not None and inspector.passed
        assert inspector.outputs["area"] == pytest.approx(52)
        assert inspector.outputs["volume"] == pytest.approx(24)


@pytest.mark.parametrize("normal_mode", ["preserve", "discard"])
def test_area_floor_and_authored_normal_policies_preserve_ticket(monkeypatch, normal_mode):
    monkeypatch.setitem(sys.modules, "open3d", None)
    mesh = TriangleMesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [5, 0, 0], [3, 2, 0]],
        [[0, 1, 2], [3, 4, 5]],
        normals=[[1, 0, 0]] * 6,
    )
    ticket = TicketClock().issue("scan")
    tool = Open3DMeshRepair(
        parameters={
            "orient_winding": False,
            "normal_mode": normal_mode,
            "minimum_triangle_area": 0.5,
        }
    )
    result = tool.execute({"mesh": ValuePacket(mesh, {"ticket": ticket})})
    assert result is not None and result.passed, tool.error
    assert result.payloads["mesh"]["ticket"] == ticket
    assert result.outputs["report"]["removed_small_faces"] == 1
    kept = result.outputs["mesh"]
    np.testing.assert_array_equal(kept.vertices, mesh.vertices[3:])
    assert result.outputs["index_map"] is NO_VALUE
    if normal_mode == "preserve":
        np.testing.assert_array_equal(kept.normals, mesh.normals[3:])
    else:
        assert kept.normals is None


def test_winding_preflight_withholds_a_nonmanifold_mesh_without_importing_open3d(monkeypatch):
    monkeypatch.setitem(sys.modules, "open3d", None)
    mesh = TriangleMesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]],
        [[0, 1, 2], [0, 1, 3], [0, 1, 4]],
    )
    tool = Open3DMeshRepair()
    result = tool.execute({"mesh": mesh})
    assert result is not None and not result.passed
    assert result.outputs["report"]["nonmanifold_edges"] == 1
    assert result.outputs["report"]["status"] == "nonmanifold_edges"
    assert result.outputs["mesh"] is NO_VALUE and not tool.current_emissions.get("mesh")


@pytest.mark.usefixtures("native")
def test_empty_mesh_and_undefined_vertex_normals_remain_unpublished():
    collinear = TriangleMesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])
    tool = Open3DMeshRepair()
    result = tool.execute({"mesh": collinear})
    assert result is not None and not result.passed
    assert result.outputs["report"]["status"] == "empty"
    assert result.outputs["mesh"] is NO_VALUE
    tool.parameters.update(remove_small_faces=False, orient_winding=False)
    result = tool.execute({"mesh": collinear})
    assert result is not None and not result.passed
    assert result.outputs["report"]["status"] == "undefined_normals"
    assert result.outputs["report"]["undefined_vertex_normals"] == 3
    assert result.outputs["mesh"] is NO_VALUE and not tool.current_emissions.get("mesh")
