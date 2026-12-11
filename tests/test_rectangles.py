"""Verify rectangle shape, repeated detection suppression and selected-fit payloads."""

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock


def example():
    image = np.full((140, 280, 3), 124, np.uint8)
    cv2.rectangle(image, (10, 25), (65, 80), (202, 190, 122), -1)
    cv2.rectangle(image, (104, 25), (184, 72), (20, 24, 23), -1)
    skew = np.array([[202, 37], [236, 37], [259, 81], [225, 81]], np.int32)
    cv2.fillConvexPoly(image, skew, (203, 209, 192))
    return image


def test_rectangles_reject_skew_and_frame_boundary_and_merge_sweep_fits():
    block = builtin_registry().create("inspect.find_rectangles")
    result = block.execute({"image": example()})
    assert result is not None, block.error
    assert result.outputs["count"] == 2
    assert result.outputs["measurements"]["duplicates_suppressed"] > 2
    shapes = sorted(result.outputs["rectangles"]["items"], key=lambda item: item["metrics"]["x"])
    np.testing.assert_allclose([item["metrics"]["x"] for item in shapes], [10, 104], atol=4)
    assert len(result.drawings["Rectangles"].objects) == 2


def test_mask_and_tight_side_ratio_filter_on_current_ticket():
    block = builtin_registry().create(
        "inspect.find_rectangles", parameters={"maximum_side_ratio": 1.08}
    )
    image = example()
    mask = np.where(np.indices(image.shape[:2])[1] < 80, 255, 0).astype(np.uint8)
    ticket = TicketClock().issue("photo")
    context = {"ticket": ticket, "spatial": frame([280, 140], "photo")}
    result = block.execute({"image": ValuePacket(image, context), "mask": mask})
    assert result is not None and result.outputs["count"] == 1, block.error
    assert result.payloads["rectangles"]["ticket"] == ticket
    assert result.outputs["rectangles"]["context"]["spatial"] == context["spatial"]
    mask[:, 60:] = 0
    result = block.execute({"image": image, "mask": mask})
    assert result is not None and not result.passed and result.outputs["count"] == 0
    assert result.fail_reasons[0]["code"] == "rectangles_not_found"
