"""Verify collection IDs, common frame handling and bounding shape results."""
import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame, packet_for


def test_enclosures_keep_collection_offset_for_data_and_localize_overlay():
    registry = builtin_registry()
    contours = registry.create("inspect.contours", parameters={
        "min_area": 0, "expected_count": 1, "offset": [20, 30],
    })
    raw = np.zeros((30, 35), np.uint8)
    raw[7:17, 6:21] = 255
    image = ValuePacket(raw, {"spatial": frame([35, 30], "camera")})
    records = contours.execute({"image": image})
    collection = packet_for(records, "collection")
    block = registry.create("inspect.contour_enclosures")
    block.exposed_outputs.append("result_graphics")
    result = block.execute({"collection": collection, "image": image})
    assert result is not None, block.error
    assert result.outputs["count"] == 1
    boxes = result.outputs["boxes"]
    assert boxes["origin"] == [20, 30] and boxes["kind"] == "boxes"
    box = boxes["items"][0]
    assert box["id"] == result.outputs["circles"]["items"][0]["id"] == 0
    assert [box["metrics"][field] for field in ("x", "y", "width", "height")] == [26, 37, 15, 10]
    radius = result.outputs["circles"]["items"][0]["geometry"]["radius"]
    assert radius == pytest.approx(np.hypot(14, 9) / 2, abs=0.001)
    assert result.payloads["overlay"]["spatial"] == image.payload["spatial"]
    assert len(result.drawings) == 3
    assert all(layer.payload["spatial"] == collection.payload["spatial"]
               for layer in result.outputs["result_graphics"].layers)
    changed = np.any(result.outputs["overlay"] != cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), axis=-1)
    assert changed[:22, :25].any() and not changed[25:].any()
    unrelated = ValuePacket(raw, {"spatial": frame([35, 30], "different")})
    assert block.execute({"collection": collection, "image": unrelated}) is None
    assert "different coordinate frames" in block.error


def test_enclosures_allow_empty_sets_and_data_only_runs():
    registry = builtin_registry()
    contours = registry.create("inspect.contours", parameters={"min_area": 0, "expected_count": 0})
    image = np.zeros((40, 40), np.uint8)
    empty = contours.execute({"image": image})
    block = registry.create("inspect.contour_enclosures", parameters={"maximum_drawn": 0})
    result = block.execute({"collection": packet_for(empty, "collection")})
    assert result is not None, block.error
    assert result.outputs["count"] == 0 and result.outputs["overlay"] is NO_VALUE
    assert not result.drawings
    cv2.rectangle(image, (7, 7), (25, 25), 255, -1)
    collection = contours.execute({"image": image})
    result = block.execute({"collection": packet_for(collection, "collection")})
    assert result is not None, block.error
    assert result.outputs["count"] == 1 and result.outputs["overlay"] is NO_VALUE
    assert not result.drawings
