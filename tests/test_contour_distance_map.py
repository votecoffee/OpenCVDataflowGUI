"""Verify continuous polygon distances on an image grid."""
import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import ValuePacket, frame


RECTANGLE = [[2, 1], [8, 1], [8, 7], [2, 7]]


def test_contour_distance_interior_exterior_and_sampled_circle():
    block = builtin_registry().create("inspect.contour_distance_map")
    block.exposed_outputs.append("result_graphics")
    dimensions = [12, 10]
    image = ValuePacket(np.zeros(dimensions[::-1], np.uint8), {"spatial": frame(dimensions, "pcb")})
    result = block.execute({"image": image, "contour": RECTANGLE})
    assert result is not None, block.error
    distance = result.outputs["distance"]
    assert distance.dtype == np.float32
    assert distance[4, 5] == result.outputs["maximum"] == 3
    assert distance[1, 2] == 0
    assert distance[0, 0] == pytest.approx(-np.sqrt(5))
    measurements = result.outputs["measurements"]
    assert measurements["inscribed_circle"] == {"center": [5, 4], "radius": 3}
    assert result.payloads["distance"]["spatial"] == image.payload["spatial"]
    assert set(result.drawings) == {"Sampled inscribed circle"}
    assert np.any(result.graphics["Sampled inscribed circle"] != result.outputs["preview"])


def test_mask_excludes_unsampled_interior_and_leaves_nan():
    block = builtin_registry().create("inspect.contour_distance_map", parameters={"make_preview": False})
    image = np.zeros((10, 12), np.uint8)
    mask = np.zeros_like(image)
    mask[0, :3] = 255
    result = block.execute({"image": image, "contour": RECTANGLE, "mask": mask})
    assert result is not None, block.error
    assert result.outputs["maximum"] == -1
    assert result.outputs["measurements"]["inscribed_circle"] is None
    assert result.outputs["measurements"]["selected_pixels"] == 3
    assert np.isfinite(result.outputs["distance"]).sum() == 3
    assert np.isnan(result.outputs["distance"][4, 5])
    assert not result.drawings


def test_work_budget_and_frame_mismatch_are_invalid(monkeypatch):
    block = builtin_registry().create("inspect.contour_distance_map")
    image = ValuePacket(np.zeros((10, 12), np.uint8), {"spatial": frame([12, 10], "pcb")})
    wrong = ValuePacket(RECTANGLE, {"spatial": frame([12, 10], "another image")})
    assert block.execute({"image": image, "contour": wrong}) is None
    assert "different coordinate frames" in block.error
    monkeypatch.setattr("opencv_dataflow.contour_distance.MAX_SEGMENT_TESTS", 1)
    assert block.execute({"image": image, "contour": RECTANGLE}) is None
    assert "point–edge tests" in block.error
