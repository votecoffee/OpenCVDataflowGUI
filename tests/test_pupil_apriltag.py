"""Qualify native AprilTag geometry and calibrated pose handling."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.geometry3d_common import camera_record
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.pupil_apriltag import DetectAprilTags, _detector

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/Optional packages/Pupil AprilTags"


@pytest.fixture
def installed_backend():
    try:
        detector = _detector(DetectAprilTags.defaults)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    assert detector.tag_detector_ptr.contents.decode_sharpening == pytest.approx(0.25)
    del detector


def test_saved_graph_preserves_decoded_corners_and_metric_tag_to_camera_pose(installed_backend):
    graph = Graph.load(EXAMPLE / "pupil_apriltags.json", builtin_registry())
    truth = json.loads((EXAMPLE / "truth.json").read_text("utf-8"))
    try:
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks()), {
            block.id: block.error for block in graph.processing_blocks()
        }
        result = graph.blocks["detector"].last_result
        assert result.outputs["count"] == 2
        assert result.outputs["pose"] is NO_VALUE
        tags, poses = result.outputs["tags"], result.outputs["poses"]
        assert [tag["id"] for tag in tags] == [7, 19]
        for tag, pose in zip(tags, poses, strict=True):
            expected = truth[str(tag["id"])]
            assert tag["family"] == "tag36h11" and tag["hamming"] == 0
            assert tag["decision_margin"] > 10
            np.testing.assert_allclose(
                tag["corners"][::-1], expected["corners_tl_tr_br_bl"], atol=1.1, rtol=0
            )
            normalized = cv2.perspectiveTransform(
                np.array([[[-1.0, 1.0]], [[1.0, 1.0]], [[1.0, -1.0]], [[-1.0, -1.0]]]),
                np.asarray(tag["homography"]),
            ).reshape(4, 2)
            np.testing.assert_allclose(normalized, tag["corners"], atol=1e-8)
            assert pose["units"] == "m" and pose["target_frame"] == "example_camera"
            assert pose["source_frame"] == f"apriltag:tag36h11:{tag['id']}"
            transform = np.asarray(pose["source_to_target"])
            np.testing.assert_allclose(transform[:3, 3], expected["translation_m"], atol=0.006)
            np.testing.assert_allclose(transform[:3, :3], expected["rotation"], atol=0.06)
            assert pose["rms_pixels"] < 1.0
        assert result.payloads["poses"]["ticket"]["value"] == "calibrated_tags.png"
        assert len(result.drawings["AprilTags"].objects) == 10
    finally:
        graph.close()


def test_mask_filters_tag_centers_and_margin_keeps_rejected_geometry(installed_backend):
    image = cv2.imread(str(EXAMPLE / "assets/calibrated_tags.png"), cv2.IMREAD_GRAYSCALE)
    mask = np.zeros_like(image)
    mask[:, :440] = 255
    block = DetectAprilTags()
    result = block.execute({"image": image, "mask": mask})
    assert result and result.passed, block.error
    assert [tag["id"] for tag in result.outputs["tags"]] == [7]
    assert result.outputs["count"] == 1 and result.outputs["poses"] == []
    rejected = DetectAprilTags(parameters={"minimum_margin": 500})
    result = rejected.execute({"image": image, "mask": mask})
    assert result and not result.passed, rejected.error
    assert result.outputs["tags"][0]["status"] == "decode_quality"


def test_camera_grid_and_pose_ambiguity_gate_automated_pose(installed_backend):
    image = cv2.imread(str(EXAMPLE / "assets/calibrated_tags.png"), cv2.IMREAD_GRAYSCALE)
    k = [[820, 0, 440], [0, 810, 300], [0, 0, 1]]
    block = DetectAprilTags(
        parameters={"tag_size_m": 0.07, "ambiguity_gap_px": 20, "max_rms_px": 100}
    )
    wrong_grid = camera_record(k, [], [640, 480])
    assert block.execute({"image": image, "camera": wrong_grid}) is None
    assert "Camera image size differs" in block.error
    aligned = camera_record(k, [], [880, 600])
    result = block.execute({"image": image, "camera": aligned})
    assert result and not result.passed, block.error
    assert result.outputs["poses"] == [] and result.outputs["pose"] is NO_VALUE
    assert all(tag["status"] == "pose_ambiguous" for tag in result.outputs["tags"])
    assert all(len(tag["pose_hypotheses"]) == 2 for tag in result.outputs["tags"])


def test_duplicate_tag_ids_do_not_repeat_a_pose_frame(installed_backend):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(dictionary, 7, 100)
    image = np.full((180, 360), 255, dtype=np.uint8)
    image[40:140, 35:135] = image[40:140, 220:320] = tag
    block = DetectAprilTags()
    result = block.execute({"image": image})
    assert result and not result.passed, block.error
    assert result.outputs["report"]["duplicate_ids"] == [7]
    assert result.outputs["count"] == 0
    assert len(result.outputs["tags"]) == 2


def test_optional_package_failure_is_contained(monkeypatch):
    monkeypatch.setitem(sys.modules, "pupil_apriltags", None)
    block = DetectAprilTags()
    assert block.execute({"image": np.zeros((60, 80), dtype=np.uint8)}) is None
    assert "apriltags" in block.error and "native library" in block.error
