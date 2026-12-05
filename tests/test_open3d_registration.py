"""Compare the Open3D and OpenCV paths and qualify independent rejection gates."""

from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.geometry3d_common import pose_record
from opencv_dataflow.open3d_registration import Open3DICP
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.pointclouds import PointCloud
from opencv_dataflow.tickets import TicketClock

PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/Optional packages/Open3D/registration/compare_icp.json"
)


@pytest.fixture
def native():
    return pytest.importorskip("open3d")


@pytest.mark.usefixtures("native")
@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_three_solvers_against_known_partial_scan_pose(profile):
    with closing(Graph.load(PROJECT, builtin_registry())) as graph:
        graph.set_run_profile(profile)
        graph.blocks["open3d_points"].exposed_outputs.append("inliers")
        graph.run()
        source = graph.blocks["source"].last_result.outputs["cloud"]
        target = graph.blocks["target"].last_result.outputs["cloud"]
        expected_rotation = cv2.Rodrigues(np.array([0.004, -0.003, 0.006]))[0]
        for key in ("open3d_points", "open3d_planes", "opencv_planes"):
            node = graph.blocks[key]
            result = node.last_result
            assert result is not None and result.passed, node.error or node.state
            outputs = result.outputs
            pose = outputs["pose"]
            aligned = outputs["cloud"]
            transform = np.asarray(pose["source_to_target"])
            np.testing.assert_allclose(transform[:3, :3], expected_rotation, atol=5e-5)
            np.testing.assert_allclose(pose["translation"], [0.001, -0.002, 0.004], atol=2e-5)
            assert pose["source_frame"] == source.frame and pose["target_frame"] == target.frame
            assert aligned.frame == target.frame and aligned.units == "m"
            np.testing.assert_array_equal(
                aligned.attributes["source_index"], source.attributes["source_index"]
            )
            np.testing.assert_allclose(aligned.normals, source.normals @ transform[:3, :3].T)
            quality = outputs["report"]["quality"]
            assert quality["inlier_count"] == 288 and quality["constraint_rank"] == 6
            assert quality["source_overlap_fraction"] == pytest.approx(288 / len(source.points))
            assert quality["target_overlap_fraction"] == pytest.approx(288 / len(target.points))
            assert quality["inlier_rmse"] < 2e-6
            assert bool(result.graphics) == (profile == "debug")
        points = graph.blocks["open3d_points"].last_result.outputs
        assert points["inliers"]["point_to_plane"] is None
        assert len(points["inliers"]["source_index"]) == 288
        assert points["report"]["native_correspondence_count"] == 288
        assert points["report"]["quality"]["point_to_plane_rmse"] is None


@pytest.mark.usefixtures("native")
def test_empty_native_correspondences_withhold_pose_and_rmse():
    xyz = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0]])
    source, target = PointCloud(xyz), PointCloud(xyz + 90, frame="target")
    node = Open3DICP(parameters={"method": "point_to_point", "correspondence_radius": 0.1})
    result = node.execute({"source": source, "target": target})
    assert result is not None and not result.passed, node.error
    assert result.outputs["pose"] is NO_VALUE and result.outputs["cloud"] is NO_VALUE
    assert result.outputs["fitness"] == 0 and result.outputs["rmse"] is NO_VALUE
    assert result.outputs["report"]["native_correspondence_count"] == 0
    assert not node.current_emissions.get("pose")


@pytest.mark.usefixtures("native")
def test_collinear_point_to_point_and_flat_point_to_plane_are_rejected():
    line = PointCloud(np.c_[np.arange(8), np.zeros((8, 2))])
    flat = PointCloud(
        [[0, 0, 0], [0, 1, 0], [0, 2, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0]],
        normals=[[0, 0, 1]] * 6,
    )
    for method, cloud, rank in (("point_to_point", line, 5), ("point_to_plane", flat, 3)):
        node = Open3DICP(parameters={"method": method, "loss": "huber" if rank == 3 else "l2"})
        result = node.execute({"source": cloud, "target": cloud})
        assert result is not None and not result.passed, node.error
        assert result.outputs["report"]["quality"]["constraint_rank"] == rank
        assert result.outputs["report"]["quality"]["source_overlap_fraction"] == 1
        assert result.outputs["pose"] is NO_VALUE and result.outputs["cloud"] is NO_VALUE
        assert {reason["code"] for reason in result.fail_reasons} == {"icp_degenerate"}


@pytest.mark.usefixtures("native")
def test_point_to_point_preserves_source_ticket_and_checks_seed():
    xyz = [[0, 0, 0], [0, 1, 0], [0, 2, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0]]
    source = PointCloud(xyz, "mm", "source", colors=np.full((6, 3), 31, np.uint8))
    target = PointCloud(np.asarray(xyz) + [2, -4, 8], "mm", "target")
    seed = np.eye(4)
    seed[:3, 3] = [2.01, -4.01, 8.01]
    pose = pose_record(seed, "source", "target", "mm")
    ticket = TicketClock().issue("pick-camera")
    node = Open3DICP(parameters={"method": "point_to_point", "correspondence_radius": 0.1})
    values = {
        "source": ValuePacket(source, {"ticket": ticket}),
        "target": target,
        "initial_pose": pose,
    }
    result = node.execute(values)
    assert result is not None and result.passed, node.error
    np.testing.assert_allclose(result.outputs["pose"]["translation"], [2, -4, 8], atol=1e-8)
    np.testing.assert_array_equal(result.outputs["cloud"].colors, source.colors)
    assert result.payloads["cloud"]["ticket"] == ticket
    bad_seed = dict(pose, target_frame="other")
    assert node.execute(dict(values, initial_pose=bad_seed)) is None
    assert "frames and units" in node.error
    assert not any(node.current_emissions.values())
