"""Calibrated rasterization and visibility against independent depth controls."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.geometry3d_common import camera_record, pose_record
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.pointclouds import PointCloud
from opencv_dataflow.tickets import TicketClock

TYPE = "3d.cloud_project"
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/opencv tools/cloud_visibility"
K = np.array([[8.0, 0.0, 3.0], [0.0, 8.0, 2.0], [0.0, 0.0, 1.0]])
SIZE = (7, 5)


def xyz(u, v, z):
    return [(u - 3) * z / 8, (v - 2) * z / 8, z]


def test_example_matches_independent_reference_labels_and_nearest_depth():
    def asset(name):
        return cv2.imread(str(EXAMPLE / "assets" / name), cv2.IMREAD_UNCHANGED)

    graph = Graph.load(EXAMPLE / "cloud_visibility.json", builtin_registry())
    try:
        graph.run()
        block = graph.blocks["project"]
        result = block.last_result
        assert result and result.passed, block.error
        outputs = result.outputs
        encoded = asset("expected_visibility.png")
        labels, overlap = encoded & 15, (encoded & 16) != 0
        truth = asset("expected_nearest_mm.png")
        known = labels > 0
        np.testing.assert_array_equal(outputs["coverage_mask"] > 0, known)
        np.testing.assert_array_equal(outputs["visible_mask"] > 0, labels == 1)
        np.testing.assert_array_equal(outputs["occluded_mask"] > 0, (labels == 2) | overlap)
        np.testing.assert_array_equal(outputs["unverified_mask"] > 0, labels >= 3)
        assert np.isnan(outputs["depth"][~known]).all()
        assert outputs["depth"].units == "m"
        np.testing.assert_allclose(outputs["depth"][known], truth[known] / 1000, atol=1e-7)
        color = outputs["color"]
        assert color.color_format == "rgb"
        assert np.all(color[overlap] == [245, 120, 35])
        assert np.all(color[known & ~overlap] == [30, 210, 140])
        stats = outputs["report"]
        assert stats["self_occluded_points"] == overlap.sum() == 560
        assert stats["reference_occluded_points"] == (labels == 2).sum() == 48
        assert stats["missing_reference_points"] == (labels == 3).sum() == 45
        assert stats["in_front_of_reference_points"] == (labels == 4).sum() == 45
        assert stats["covered_pixels"] == 2508
        assert len(outputs["visible_cloud"].points) == (labels == 1).sum()
        assert len(outputs["occluded_cloud"].points) == 608
        assert len(outputs["unverified_cloud"].points) == 90
    finally:
        graph.close()


def test_pose_units_ties_and_subset_provenance():
    camera = camera_record(K, [], SIZE, frame="target")
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    offset = np.array([0.05, -0.1, 0.2])
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, offset * 1000
    pose = pose_record(transform, "source", "target", "mm")
    target_xyz = np.array([xyz(2, 2, z) for z in (1.0, 1.0, 1.004, 1.5)] + [xyz(5, 2, 1.0)])
    points = (target_xyz - offset) @ rotation * 1000
    colors = np.array([[1, 2, 3], [200, 201, 202], [4, 5, 6], [9, 8, 7], [8, 0, 1]])
    source_grid = frame([5, 1], "source-grid")
    clock = TicketClock()
    cloud_ticket, reference_ticket = clock.issue("cloud"), clock.issue("reference")
    cloud = PointCloud(
        points,
        "mm",
        "source",
        colors=colors,
        pixels=np.c_[np.arange(5), np.zeros(5, int)],
        source_size=(5, 1),
        metadata={"spatial": source_grid, "ticket": cloud_ticket},
    )
    reference = np.zeros(SIZE[::-1], np.uint16)
    reference[2, 2] = 1000
    grid = frame(SIZE, "reference-grid")
    block = builtin_registry().create(TYPE, parameters={"surface_tolerance_m": 0.005})
    result = block.execute(
        {
            "cloud": cloud,
            "camera": camera,
            "transform": pose,
            "reference_depth": ValuePacket(
                reference, {"spatial": grid, "ticket": reference_ticket}
            ),
        }
    )
    assert result and result.passed, block.error
    out = result.outputs
    np.testing.assert_array_equal(out["color"][2, 2], colors[0])
    assert out["depth"][2, 2] == pytest.approx(1.0)
    np.testing.assert_array_equal(out["visible_cloud"].pixels[:, 0], [0, 1, 2])
    np.testing.assert_array_equal(out["occluded_cloud"].pixels[:, 0], [3])
    np.testing.assert_array_equal(out["unverified_cloud"].pixels[:, 0], [4])
    assert out["visible_cloud"].frame == "source" and out["visible_cloud"].units == "mm"
    assert result.payloads["color"]["spatial"] == grid
    assert result.payloads["color"]["ticket"] == reference_ticket
    assert result.payloads["visible_cloud"]["spatial"] == source_grid
    assert result.payloads["visible_cloud"]["ticket"] == cloud_ticket
    assert out["visible_mask"][2, 2] == out["occluded_mask"][2, 2] == 255


def test_pixel_cells_clipping_and_selection_without_reference():
    points = np.array(
        [
            xyz(-0.5, 2, 1),
            xyz(6.5, 2, 1),
            xyz(2.5, 2, 1),
            xyz(2, 2, 0.125),
            xyz(3, 2, 3),
            xyz(2, 2, -1),
            xyz(1, 1, 1),
        ]
    )
    mask = np.zeros(SIZE[::-1], np.uint8)
    mask[2, :4] = 255
    region = {
        "model": "image_region_v1",
        "shape": "rectangle",
        "image_size": list(SIZE),
        "rectangle": [0, 0, 7, 4],
    }
    block = builtin_registry().create(TYPE, parameters={"minimum_z_m": 0.25, "maximum_z_m": 2})
    result = block.execute(
        {
            "cloud": PointCloud(points),
            "camera": camera_record(K, [], SIZE),
            "mask": mask,
            "region": region,
        }
    )
    assert result and result.passed, block.error
    out = result.outputs
    assert out["color"] is NO_VALUE
    np.testing.assert_array_equal(np.nonzero(out["visible_mask"])[1], [0, 3])
    assert not out["occluded_mask"].any() and not out["unverified_mask"].any()
    assert out["report"]["behind_camera_points"] == 1
    assert out["report"]["clipped_z_points"] == 2
    assert out["report"]["outside_camera_grid_points"] == 1
    assert out["report"]["outside_selection_points"] == 1
    assert out["report"]["projected_points"] == 2
    assert not out["report"]["compared_to_reference"]


def test_selection_rejects_an_unrelated_reference_grid():
    block = builtin_registry().create(TYPE)
    values = np.ones(SIZE[::-1], np.float32)
    mask = np.full(SIZE[::-1], 255, np.uint8)
    result = block.execute(
        {
            "cloud": PointCloud([[0, 0, 1]]),
            "camera": camera_record(K, [], SIZE),
            "reference_depth": ValuePacket(values, {"spatial": frame(SIZE, "grid-a")}),
            "mask": ValuePacket(mask, {"spatial": frame(SIZE, "grid-b")}),
        }
    )
    assert result is None
    assert "Selection coordinate frame differs" in block.error


def test_projection_uses_pinhole_distortion():
    # x/z=0.5, k1=0.75 yields u=7.75 instead of 7.0 at the same pinhole intrinsics.
    camera = camera_record(K, [0.75, 0.0, 0.0, 0.0], (12, 7))
    block = builtin_registry().create(TYPE)
    result = block.execute({"cloud": PointCloud([[0.5, 0, 1]]), "camera": camera})
    assert result and result.passed, block.error
    assert result.outputs["depth"][2, 8] == 1
    assert np.isnan(result.outputs["depth"][2, 7])


def test_missing_projection_has_empty_masks_and_failure_status():
    block = builtin_registry().create(TYPE)
    result = block.execute(
        {
            "cloud": PointCloud([[0, 0, -1]]),
            "camera": camera_record(K, [], SIZE),
        }
    )
    assert result and not result.passed, block.error
    assert np.isnan(result.outputs["depth"]).all()
    assert result.fail_reasons[0]["code"] == "no_projected_cloud_samples"
    assert not result.outputs["coverage_mask"].any()
    assert not len(result.outputs["visible_cloud"].points)


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("frame", "Connect a transform"),
        ("units", "requires metric cloud units"),
        ("reference", "Camera image size differs"),
        ("oversize", "projection limit"),
        ("wrong_pose", "map the cloud frame to the camera"),
    ],
)
def test_invalid_inputs_are_rejected(mode, message):
    block = builtin_registry().create(TYPE)
    cloud = PointCloud(
        [[0, 0, 1]],
        "unitless" if mode == "units" else "m",
        "source" if mode == "frame" else "camera",
    )
    camera = camera_record(K, [], (4000, 4000) if mode == "oversize" else SIZE)
    inputs = {"cloud": cloud, "camera": camera}
    if mode == "reference":
        inputs["reference_depth"] = np.ones((7, 7), np.float32)
    if mode == "wrong_pose":
        inputs["transform"] = pose_record(np.eye(4), "camera", "other")
    assert block.execute(inputs) is None
    assert message in block.error


def test_archive_color_uses_nearest_depth_verified_owners_and_rgb_channels():
    points = [xyz(2, 2, 0.8), xyz(2, 2, 1), xyz(4, 2, 1), xyz(5, 2, 1)]
    colors = [[240, 0, 0], [0, 0, 0], [99, 30, 13], [80, 24, 11]]
    cloud = PointCloud(points, colors=colors)
    depth = np.zeros(SIZE[::-1], np.float32)
    depth[2, [2, 4, 5]] = 1
    reference = np.zeros((*SIZE[::-1], 3), np.uint8)
    reference[2, 4], reference[2, 5] = [13, 30, 100], [11, 24, 82]
    grid = frame(SIZE, "reference")
    clock = TicketClock()
    context = {"spatial": grid, "ticket": clock.issue("camera")}
    block = builtin_registry().create(TYPE, parameters={
        "surface_tolerance_m": 0.25, "reference_tolerance_m": 0.01,
        "color_channel_tolerance": 1, "minimum_color_match_fraction": 0.5,
    })
    inputs = {
        "cloud": cloud, "camera": camera_record(K, [], SIZE),
        "reference_depth": ValuePacket(depth, context),
        "reference_color": ValuePacket(reference, context),
    }
    result = block.execute(inputs)
    assert result is not None and result.passed, block.error
    assert result.outputs["visible_mask"][2, 2] == 255
    assert result.outputs["visible_cloud"].colors[0].tolist() == [0, 0, 0]
    assert result.outputs["color"][2, 2].tolist() == [240, 0, 0]
    report = result.outputs["report"]["color_comparison"]
    assert report["eligible_pixels"] == report["compared_pixels"] == 2
    assert report["match_fraction"] == 0.5 and report["max_channel_error"] == 2
    np.testing.assert_array_equal(np.argwhere(result.outputs["color_mismatch_mask"]), [[2, 5]])
    assert result.payloads["color_mismatch_mask"]["spatial"] == grid
    assert result.drawings["Archive color mismatches"].source == "reference_color"

    block.parameters["minimum_color_match_fraction"] = 0.51
    block.set_graphics_mode("off")
    result = block.execute(inputs)
    assert not result.passed
    assert result.fail_reasons[0]["code"] == "cloud_color_out_of_tolerance"
    assert result.outputs["report"]["color_comparison"] == report | {"minimum_match_fraction": 0.51}
    assert not result.drawings


@pytest.mark.parametrize("colors", [None, [[9, 8, 7]]])
def test_archive_color_requires_attribute_and_verified_sample(colors):
    block = builtin_registry().create(TYPE)
    reference_color = np.zeros((*SIZE[::-1], 3), np.uint8)
    result = block.execute({
        "cloud": PointCloud([xyz(2, 2, 1)], colors=colors), "camera": camera_record(K, [], SIZE),
        "reference_depth": np.zeros(SIZE[::-1], np.float32), "reference_color": reference_color,
    })
    assert result is not None and not result.passed, block.error
    report = result.outputs["report"]["color_comparison"]
    assert report["compared_pixels"] == 0 and report["match_fraction"] is None
    assert result.outputs["color_mismatch_mask"] is NO_VALUE
    assert result.fail_reasons[0]["code"] == (
        "cloud_color_missing" if colors is None else "cloud_color_no_verified_pixels"
    )


@pytest.mark.parametrize("conflict", ["frame", "ticket"])
def test_archive_color_rejects_wrong_capture_grid_or_ticket(conflict):
    block = builtin_registry().create(TYPE)
    clock = TicketClock()
    primary = clock.issue("capture")
    depth_context = {"spatial": frame(SIZE, "depth"), "ticket": primary}
    color_context = {
        "spatial": frame(SIZE, "rgb" if conflict == "frame" else "depth"),
        "ticket": clock.issue("capture") if conflict == "ticket" else primary,
    }
    result = block.execute({
        "cloud": PointCloud([xyz(2, 2, 1)], colors=[[7, 8, 9]]),
        "camera": camera_record(K, [], SIZE),
        "reference_depth": ValuePacket(np.ones(SIZE[::-1], np.float32), depth_context),
        "reference_color": ValuePacket(np.zeros((*SIZE[::-1], 3), np.uint8), color_context),
    })
    assert result is None and block.error_kind == "invalid"
    assert ("grids differ" if conflict == "frame" else "capture ticket") in block.error


def test_source_pixel_check_includes_hidden_and_unprojectable_rows():
    cloud = PointCloud(
        [xyz(2.25, 2, 1), xyz(2.2, 2, 1.5), xyz(4, 2, 1), xyz(5, 2, -1)],
        pixels=[[2, 2], [3, 2], [4, 2], [5, 2]], source_size=SIZE,
    )
    block = builtin_registry().create(TYPE, parameters={"source_pixel_tolerance": 0.1})
    result = block.execute({"cloud": cloud, "camera": camera_record(K, [], SIZE)})
    assert result is not None and not result.passed, block.error
    report = result.outputs["report"]
    assert report["covered_pixels"] == 2 and report["self_occluded_points"] == 1
    check = report["source_pixel_check"]
    assert check["compared_points"] == 3
    assert check["mismatched_points"] == 2
    assert check["unprojectable_points"] == 1
    assert check["max_error_px"] == pytest.approx(0.8)
    assert check["match_fraction"] == 0.25
    assert {r["code"] for r in result.fail_reasons} == {
        "cloud_source_pixel_error", "cloud_source_pixel_unprojectable",
    }
    np.testing.assert_array_equal(
        np.argwhere(result.outputs["source_pixel_mismatch_mask"]), [[2, 2], [2, 3], [2, 5]],
    )

    block.parameters["source_pixel_tolerance"] = -1
    unchecked = block.execute({"cloud": cloud, "camera": camera_record(K, [], SIZE)})
    assert unchecked.passed
    assert "source_pixel_check" not in unchecked.outputs["report"]
    assert unchecked.outputs["source_pixel_mismatch_mask"] is NO_VALUE


@pytest.mark.parametrize("pixels", [None, [[2, 2]]])
def test_source_pixel_check_requires_recorded_target_grid(pixels):
    cloud = PointCloud([xyz(2, 2, 1)], pixels=pixels, source_size=(9, 7) if pixels else None)
    block = builtin_registry().create(TYPE, parameters={"source_pixel_tolerance": 0.1})
    result = block.execute({"cloud": cloud, "camera": camera_record(K, [], SIZE)})
    assert result is not None and not result.passed, block.error
    assert result.outputs["report"]["source_pixel_check"]["match_fraction"] is None
    assert result.outputs["source_pixel_mismatch_mask"] is NO_VALUE
    assert {r["code"] for r in result.fail_reasons} == {"cloud_source_pixels_unavailable"}


@pytest.mark.local_examples
def test_archive_pixel_centers_replay_without_changing_rounded_depth_or_rgb(tmp_path):
    case = Path(__file__).resolve().parents[1] / "examples/applications/rgbd_archive_review"
    relocated = tmp_path / "archive"
    shutil.copytree(case, relocated)
    controls = [("pixel_centers", True), ("shifted_pixel_centers", False)]
    for name, passed in controls:
        saved = tmp_path / f"{name} review.json"
        with ProjectSession.open(relocated / f"{name}.json") as project:
            project.save(saved)
        with ProjectSession.open(saved) as project:
            graph = project.graph
            assert validate_graph(graph)["valid"]
            graph.filmstrip_enabled = True
            graph.run()
            raster = graph.blocks["project"].last_result
            assert raster is not None, graph.blocks["project"].error
            report = raster.outputs["report"]
            assert report["covered_pixels"] == report["visible_points"] == 18234
            assert report["color_comparison"]["matched_pixels"] == 18234
            assert graph.blocks["verify"].last_result.passed
            check = report["source_pixel_check"]
            assert check["compared_points"] == 18234 and check["unprojectable_points"] == 0
            assert check["max_error_px"] == pytest.approx(0 if passed else 0.25, abs=0.001)
            assert check["mismatched_points"] == (0 if passed else 400)
            rejected = raster.outputs["source_pixel_mismatch_mask"] != 0
            assert rejected.sum() == check["mismatched_points"]
            assert "skipped 0" in graph.blocks["color_review"].last_result.message
            final = graph.blocks["judgment"].last_result
            assert final.passed is passed
            assert {r["code"] for r in final.fail_reasons} == (
                set() if passed else {"cloud_source_pixel_error"}
            )
            [row] = graph.filmstrip.snapshot()
            assert row["state"] == ("pass" if passed else "fail") and row["thumbnail"]
