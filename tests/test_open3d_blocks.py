"""Native CPU geometry, point-row provenance and optional-package behavior."""

import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import catalog
from opencv_dataflow.assistant_cli import example_index
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.open3d_blocks import Open3DNormals, Open3DVoxelCloud
from opencv_dataflow.payloads import ValuePacket
from opencv_dataflow.pointclouds import PointCloud
from opencv_dataflow.tickets import TicketClock

BASE = Path(__file__).resolve().parents[1]
PROJECT = BASE / "examples/Optional packages/Open3D/voxel_and_normals.json"


@pytest.fixture
def native():
    return pytest.importorskip("open3d")


def test_optional_package_is_discoverable_without_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "open3d", None)
    registry = builtin_registry()
    by_id = {record["type"]: record for record in catalog(registry, "Open3D")}
    assert by_id["open3d.voxel_cloud"]["package"] == "Open3D"
    assert by_id["open3d.cloud_normals"]["package"] == "Open3D"
    index = {Path(record["project"]): record for record in example_index(BASE, "open3d")}
    assert index[PROJECT]["package"] == "Open3D"
    node = registry.create("open3d.voxel_cloud")
    result = node.execute({"cloud": PointCloud([[0, 0, 0]])})
    assert result is None and ".[open3d]" in node.error
    assert not any(node.current_emissions.values())


@pytest.mark.usefixtures("native")
@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_project_against_known_membership_and_geometry(profile):
    with closing(Graph.load(PROJECT, builtin_registry())) as graph:
        graph.set_run_profile(profile)
        graph.run()
        source, sample, normals, measure = (
            graph.blocks[key] for key in ("source", "sample", "normals", "measure")
        )
        for node in (source, sample, normals, measure):
            assert node.last_result is not None and node.last_result.passed, node.error
        assert source.last_result.outputs["count"] == 162
        assert sample.last_result.outputs["voxel_counts"] == [2] * 81
        cloud = normals.last_result.outputs["cloud"]
        assert cloud.units == "mm" and cloud.frame == "fixture"
        xy = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5)), axis=-1).reshape(-1, 2)
        np.testing.assert_array_equal(cloud.points, np.column_stack((xy + 0.5, np.full(81, 10))))
        np.testing.assert_array_equal(cloud.colors, np.tile([48, 108, 156], (81, 1)))
        np.testing.assert_array_equal(cloud.normals, np.tile([0, 0, 1], (81, 1)))
        np.testing.assert_array_equal(cloud.attributes["intensity"], np.full(81, 6.0))
        assert "source_index" not in cloud.attributes and cloud.pixels is None
        assert normals.last_result.outputs["report"]["unsupported_points"] == 0
        assert measure.last_result.outputs["measurements"]["centroid"] == [0.5, 0.5, 10]


@pytest.mark.usefixtures("native")
def test_cloud_bounds_sampling_and_optional_normal_averaging():
    points = [[-4.125, 0, 1], [-3.875, 0, 1], [-3, 0, 1]]
    cloud = PointCloud(points, normals=[[0, 0, 1]] * 3)
    node = Open3DVoxelCloud(parameters={"voxel_size": 1, "normal_policy": "average"})
    result = node.execute({"cloud": cloud})
    assert result is not None, node.error
    np.testing.assert_array_equal(result.outputs["cloud"].points, [[-4, 0, 1], [-3, 0, 1]])
    np.testing.assert_array_equal(result.outputs["cloud"].normals, [[0, 0, 1]] * 2)
    opposing = PointCloud(points, normals=[[0, 0, 1], [0, 0, -1], [0, 0, 1]])
    assert node.execute({"cloud": opposing}) is None and "normals cancel" in node.error
    assert not any(node.current_emissions.values())


@pytest.mark.usefixtures("native")
def test_normal_support_and_provenance_on_partial_output():
    cloud = PointCloud(
        [[0, 0, 2], [1, 0, 2], [0, 1, 2], [1, 1, 2], [50, 50, 2]],
        units="mm",
        frame="fixture",
        pixels=[[0, 0], [1, 0], [0, 1], [1, 1], [2, 2]],
        source_size=(3, 3),
        colors=np.arange(15, dtype=np.uint8).reshape(5, 3),
        attributes={"intensity": [0, 1, 2, 3, float("nan")], "source_index": [11, 12, 13, 14, 15]},
        metadata={"source": "fixture"},
    )
    ticket = TicketClock().issue("fixture")
    block = Open3DNormals(
        parameters={"search": "hybrid", "radius": 1.5, "orientation_reference": [0, 0, -1]}
    )
    result = block.execute({"cloud": ValuePacket(cloud, {"ticket": ticket})})
    assert result is not None and result.passed, block.error
    assert result.outputs["report"]["unsupported_points"] == 1
    fitted = result.outputs["cloud"]
    for field in ("points", "pixels", "colors"):
        np.testing.assert_array_equal(getattr(fitted, field), getattr(cloud, field)[:4])
    np.testing.assert_array_equal(fitted.attributes["source_index"], [11, 12, 13, 14])
    np.testing.assert_array_equal(fitted.normals, [[0, 0, -1]] * 4)
    assert fitted.metadata == cloud.metadata and fitted.source_size == cloud.source_size
    assert result.payloads["cloud"]["ticket"] == ticket
    assert cloud.normals is None

    collinear = PointCloud([[i, 0, 0] for i in range(5)])
    block.parameters.update(search="knn")
    result = block.execute({"cloud": collinear})
    assert result is not None and not result.passed
    assert result.outputs["report"]["unsupported_points"] == 5
    assert result.outputs["count"] == 0


def test_voxel_budget_is_checked_before_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "open3d", None)
    block = Open3DVoxelCloud(parameters={"maximum_points": 1})
    assert block.execute({"cloud": PointCloud([[0, 0, 0], [1, 0, 0]])}) is None
    assert "point limit" in block.error
