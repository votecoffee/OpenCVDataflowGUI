"""Verify joint color models keep the dependence between image channels."""
import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame


@pytest.fixture
def registry():
    return builtin_registry()


def tagged_hsv(rows):
    return ImageArray(np.array(rows, np.uint8), "hsv")


def test_joint_color_histogram_counts_masked_pixels_and_excludes_upper_bound(registry):
    hsv = tagged_hsv([[[5, 5, 120], [15, 5, 120], [180, 15, 120]],
                      [[5, 15, 120], [15, 15, 120], [5, 20, 120]]])
    mask = np.array([[255, 255, 255], [255, 0, 255]], np.uint8)
    h = registry.create("inspect.joint_histogram", parameters={
        "x_bins": 2, "y_bins": 2, "x_max": 20, "y_max": 20,
    })
    space = frame([3, 2], "frame")
    result = h.execute({"image": ValuePacket(hsv, {"spatial": space}), "mask": mask})
    assert result is not None, h.error
    model = result.outputs["histogram"]
    assert model["counts"] == [[1, 1], [1, 0]]
    assert model["samples"] == 3
    assert result.outputs["plot"].shape == (240, 320, 3)
    assert result.payloads.get("plot", {}).get("spatial") != space
    bad_mask = ValuePacket(mask, {"spatial": frame([3, 2], "other")})
    assert h.execute({"image": ValuePacket(hsv, {"spatial": space}), "mask": bad_mask}) is None
    assert "Selection coordinate frame differs" in h.error
    assert h.execute({"image": hsv, "mask": np.zeros_like(mask)}) is None
    assert "No selected samples" in h.error


def test_joint_comparison_detects_different_pairs_with_identical_marginals(registry):
    block = registry.create("inspect.joint_histogram", parameters={
        "x_bins": 2, "y_bins": 2, "x_max": 20, "y_max": 20,
    })
    ref = tagged_hsv([[[5, 5, 100], [15, 15, 100]]])
    sample = tagged_hsv([[[5, 15, 100], [15, 5, 100]]])
    a, b = (block.execute({"image": image}).outputs["histogram"] for image in (ref, sample))
    compare = registry.create("inspect.compare_histograms")
    result = compare.execute({"reference": a, "sample": b})
    assert result is not None, compare.error
    assert result.outputs["value"] == pytest.approx(1.0)
    assert result.outputs["measurements"]["channels"] == {"H/S": 1.0}
    off_grid = {**b, "counts": [[0, 1, 1], [1, 0, 0]]}
    assert compare.execute({"reference": a, "sample": off_grid}) is None
    assert "same ordered channels" in compare.error
    assert compare.execute({"reference": a, "sample": {**b, "channels": ["S", "H"]}}) is None
    compare.parameters["method"] = "earth_movers_distance"
    assert compare.execute({"reference": a, "sample": b}) is None
    assert "requires per-channel" in compare.error


def test_joint_backprojection_matches_native_and_masks_output(registry):
    hsv = tagged_hsv([[[5, 5, 10], [12, 5, 10], [5, 12, 10], [12, 12, 10], [20, 12, 10]]])
    model = {
        "model": "joint_histogram_v1", "channels": ["H", "S"],
        "ranges": [[0, 20], [0, 20]], "counts": [[3, 1], [4, 2]],
    }
    block = registry.create("inspect.histogram_backproject", parameters={
        "normalization": "min_max", "scale": 255,
    })
    mask = np.array([[255, 255, 0, 255, 255]], np.uint8)
    result = block.execute({"image": hsv, "histogram": model, "mask": mask})
    assert result is not None, block.error
    native = cv2.normalize(np.float32(model["counts"]), None, 0, 255, cv2.NORM_MINMAX)
    expected = cv2.calcBackProject(
        [np.asarray(hsv, dtype=np.float32)], [0, 1], native, [0, 20, 0, 20], 1
    )
    expected[mask == 0] = 0
    np.testing.assert_allclose(result.outputs["image"], expected, atol=1e-5)
    assert result.outputs["image"][0, -1] == 0
    block.parameters["channel"] = "H"
    assert block.execute({"image": hsv, "histogram": model}) is None
    assert "Select Auto" in block.error
