"""Targeted checks for multi-zone color judgment and coverage."""

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import ValuePacket, frame


def recipe(name, rectangle, reference, limit=1.0):
    return {
        "name": name,
        "rectangle": rectangle,
        "reference_lab": reference,
        "maximum_delta_e": limit,
    }


def color_image():
    image = np.full((12, 20, 3), [119, 70, 31], dtype=np.uint8)
    image[:, 10:] = [37, 81, 144]
    colors = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    return image, colors[0, 0].tolist(), colors[0, -1].tolist()


def tool(zones, **parameters):
    return builtin_registry().create(
        "inspect.verify_color_zones", parameters={"zones": zones, **parameters}
    )


def test_color_zones_report_independent_decisions_and_retain_source_packet():
    image, blue, amber = color_image()
    block = tool(
        [recipe("Blue", [1, 1, 8, 8], blue, limit=0), recipe("Changed", [11, 1, 8, 8], blue)]
    )
    context = {"spatial": frame([20, 12], "camera")}
    result = block.execute({"image": ValuePacket(image, context)})
    assert result is not None, block.error
    rows = result.outputs["report"]["zones"]
    assert not result.outputs["matched"]
    assert rows[0]["passed"] and rows[0]["delta_e"] == pytest.approx(0, abs=1e-6)
    assert rows[1]["mean_lab"] == pytest.approx(amber, abs=0.002)
    assert rows[1]["delta_e"] > 10
    assert result.fail_reasons == [
        {
            "code": "color_zone_delta_e",
            "message": f"Changed: Delta E {rows[1]['delta_e']:.2f} exceeds 1",
        }
    ]
    np.testing.assert_array_equal(result.outputs["image"], image)
    assert result.payloads["image"]["spatial"] == context["spatial"]
    assert set(result.drawings) == {"Blue", "Changed"}


def test_clip_gate_and_mask_require_fraction_of_entire_zone():
    image, blue, _ = color_image()
    image[1:9, 1:3] = 255
    mask = np.full(image.shape[:2], 255, np.uint8)
    mask[1:9, 8] = 0
    block = tool(
        [recipe("Coverage", [1, 1, 8, 8], blue)],
        maximum_lightness=95.0,
        minimum_usable_fraction=0.625,
        minimum_pixels=40,
    )
    result = block.execute({"image": image, "mask": mask})
    assert result is not None, block.error
    row = result.outputs["report"]["zones"][0]
    assert result.passed and row["selected_pixels"] == 56 and row["usable_pixels"] == 40
    mask[1, 7] = 0
    result = block.execute({"image": image, "mask": mask})
    assert result is not None and not result.passed
    row = result.outputs["report"]["zones"][0]
    assert row["reason"] == "color_zone_insufficient_pixels" and row["delta_e"] is None
    assert row["usable_pixels"] == 39


def test_zone_is_not_silently_clipped_or_moved_to_another_grid():
    image, blue, _ = color_image()
    block = tool([recipe("Outside", [18, 1, 8, 8], blue)])
    result = block.execute({"image": image})
    assert result is not None and not result.passed
    row = result.outputs["report"]["zones"][0]
    assert row["reason"] == "color_zone_outside_image" and row["total_pixels"] == 64
    assert not result.drawings

    mask = np.zeros(image.shape[:2], np.uint8)
    assert (
        block.execute(
            {
                "image": ValuePacket(image, {"spatial": frame([20, 12], "camera")}),
                "mask": ValuePacket(mask, {"spatial": frame([20, 12], "unrelated")}),
            }
        )
        is None
    )
    assert "same capture grid" in block.error


@pytest.mark.parametrize(
    "change, expected",
    [
        ({"rectangle": [0, 0, True, 10]}, "whole-pixel"),
        ({"reference_lab": [101, 0, 0]}, "invalid Lab"),
        ({"maximum_delta_e": -0.01}, "must be in"),
    ],
)
def test_invalid_zone_configuration_is_flagged(change, expected):
    with pytest.raises(ValueError, match=expected):
        block = tool([{**recipe("Zone", [0, 0, 8, 8], [20, 0, 0]), **change}])
        block.validate_parameters()


def test_duplicate_names_and_reversed_lightness_range_are_flagged():
    zone = recipe("Target", [0, 0, 8, 8], [20, 0, 0])
    with pytest.raises(ValueError, match="unique"):
        tool([zone, zone]).validate_parameters()
    with pytest.raises(ValueError, match="Minimum L"):
        tool([zone], minimum_lightness=90, maximum_lightness=10).validate_parameters()
