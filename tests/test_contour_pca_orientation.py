"""PCA contours carry an axial orientation into downstream feature poses."""
import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import ValuePacket, frame, packet_for


def test_contour_pca_preserves_offsets_and_feeds_a_feature_pose():
    registry = builtin_registry()
    contours = registry.create("inspect.contours", parameters={
        "min_area": 0, "expected_count": 2, "approximation": "none", "offset": [14, 17],
    })
    pixels = np.zeros((100, 150), np.uint8)
    cv2.rectangle(pixels, (12, 15), (78, 35), 255, -1)
    cv2.circle(pixels, (109, 64), 17, 255, -1)
    image = ValuePacket(pixels, {"spatial": frame([150, 100], "camera")})
    items = contours.execute({"image": image})
    collection = packet_for(items, "collection")
    block = registry.create("inspect.contour_pca_orientation")
    result = block.execute({"collection": collection, "image": image})
    assert result is not None, block.error
    assert result.outputs["count"] == 2
    assert result.outputs["oriented_count"] == 1
    full, stable = (result.outputs[key] for key in ("collection", "oriented"))
    assert stable["origin"] == full["origin"] == [14, 17]
    record, = stable["items"]
    assert record["metrics"]["angle"] == pytest.approx(0)
    assert record["geometry"]["principal_axes"]["center"] == pytest.approx([59, 42])
    assert any(item["metrics"]["angle"] is None for item in full["items"])
    assert result.payloads["overlay"]["spatial"] == image.payload["spatial"]
    assert result.outputs["overlay"].shape == (100, 150, 3)

    feature = registry.create("pose.from_feature", parameters={"angle_mode": "feature"})
    selected = feature.execute({"image": image, "features": packet_for(result, "oriented")})
    assert selected is not None, feature.error
    assert selected.outputs["pose"]["origin"] == pytest.approx([45, 25])
    assert selected.outputs["pose"]["angle_degrees"] == pytest.approx(0)

    unrelated = ValuePacket(pixels, {"spatial": frame([150, 100], "other")})
    assert block.execute({"collection": collection, "image": unrelated}) is None
    assert "different coordinate frames" in block.error


def test_contour_pca_matches_independent_covariance():
    registry = builtin_registry()
    points = np.round(cv2.boxPoints(((70, 50), (80, 20), 26))).astype(np.int32)
    image = np.zeros((120, 150), np.uint8)
    cv2.fillConvexPoly(image, points, 255)
    contours = registry.create("inspect.contours", parameters={
        "min_area": 0, "expected_count": 1, "approximation": "none",
    })
    collected = contours.execute({"image": image})
    block = registry.create("inspect.contour_pca_orientation", parameters={"maximum_drawn": 0})
    result = block.execute({"collection": packet_for(collected, "collection")})
    assert result is not None, block.error
    match, = result.outputs["oriented"]["items"]
    axes = match["geometry"]["principal_axes"]
    dense = np.asarray(match["geometry"]["points"], dtype=np.float64)
    values, basis = np.linalg.eigh(np.cov(dense, rowvar=False, bias=True))
    np.testing.assert_allclose(axes["variances"], values[::-1])
    np.testing.assert_allclose(axes["center"], dense.mean(axis=0))
    np.testing.assert_allclose(abs(np.dot(axes["directions"][0], basis[:, 1])), 1)
    assert not result.drawings


def test_line_fit_emits_a_drawable_in_the_point_frame():
    registry = builtin_registry()
    block = registry.create("inspect.fit_shape", parameters={"line_distance": "huber"})
    payload = {"spatial": frame([60, 60], "points")}
    block.exposed_outputs.append("result_graphics")
    fit = block.execute({"points": ValuePacket([[5, 12], [16, 12], [25, 12]], payload)})
    assert fit is not None, block.error
    layer, = fit.outputs["result_graphics"].layers
    assert layer.name == "Fitted line" and layer.payload["spatial"] == payload["spatial"]
    np.testing.assert_allclose(layer.objects[0].points, [[5, 12], [25, 12]])
