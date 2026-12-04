"""Check native swirl sampling and exact selection transfer on the warped grid."""

import math
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.remap_maps import COORDINATE_MAP_TAG
from opencv_dataflow.tickets import TicketClock

transform = pytest.importorskip("skimage.transform")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/swirl_selection/swirl_selection.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.swirl", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_example_transfers_source_selection_to_the_matching_swirl(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["panel"].last_result
        swirl = graph.blocks["swirl"].last_result
        selection = graph.blocks["selection"].last_result
        pixels = swirl.outputs["image"]
        assert pixels.shape == (104, 132) and pixels.dtype == np.uint16
        np.testing.assert_array_equal(selection.outputs["image"], pixels)
        donor_x = swirl.outputs["map_x"]
        donor_y = swirl.outputs["map_y"]
        x = np.floor(donor_x + 0.5).astype(int)
        y = np.floor(donor_y + 0.5).astype(int)
        selected = (63 <= x) & (x < 84) & (33 <= y) & (y < 57)
        np.testing.assert_array_equal(selection.outputs["mask"], selected * 255)
        assert selected.any() and not selected[33:57, 63:84].all()
        assert np.any(swirl.outputs["valid_mask"] == 0)
        assert bool(swirl.drawings) == bool(selection.drawings) == (profile == "debug")
        target_frame = swirl.payloads["image"]["spatial"]
        assert target_frame != source.payloads["image"]["spatial"]
        assert selection.payloads["region"]["spatial"] == target_frame
        assert selection.payloads["image"]["ticket"] == source.payloads["image"]["ticket"]
    finally:
        graph.close()


def test_native_color_quintic_and_linear_coordinate_ramps_agree():
    y, x = np.mgrid[:23, :35]
    source = ImageArray(np.stack((x * 1.1, y * -2, x + y, y / 23), axis=-1), "rgba")
    ticket = TicketClock().issue("panel")
    spatial = frame([35, 23], "source")
    packet = ValuePacket(source, {"spatial": spatial, "ticket": ticket})
    params = {
        "center": [12.7, 11.1],
        "strength": -2.3,
        "rotation_degrees": 21,
        "radius": 19,
        "width": 38,
        "height": 31,
        "interpolation": "quintic",
        "border": "symmetric",
        "clip": False,
    }
    result = _block(**params).execute({"image": packet})
    assert result is not None and result.passed
    common = dict(
        center=params["center"],
        strength=params["strength"],
        rotation=math.radians(params["rotation_degrees"]),
        radius=params["radius"],
        output_shape=(31, 38),
        mode=params["border"],
        clip=False,
        preserve_range=True,
    )
    output = result.outputs["image"]
    expected = transform.swirl(np.asarray(source), order=5, **common)
    np.testing.assert_allclose(output, expected, atol=1e-11, rtol=0)
    assert output.dtype == np.float64 and image_format(output) == "rgba"
    assert result.payloads["image"]["ticket"] == ticket
    coverage = result.outputs["valid_mask"] != 0
    for axis, ramp in (("x", x), ("y", y)):
        port = f"map_{axis}"
        expected_coordinate = transform.swirl(ramp.astype(float), order=1, **common)
        np.testing.assert_allclose(
            result.outputs[port][coverage], expected_coordinate[coverage], atol=2e-6, rtol=0
        )
        tag = result.payloads[port][COORDINATE_MAP_TAG]
        assert tag["axis"] == axis
        assert tag["source_spatial"] == spatial
        assert tag["output_spatial"] == result.payloads["valid_mask"]["spatial"]
        assert tag["id"] == result.outputs["report"]["map_id"]


def test_default_center_identity_and_validation():
    image = np.arange(7 * 9, dtype=np.uint16).reshape(7, 9)
    block = _block(strength=0)
    result = block.execute({"image": image})
    assert result is not None and result.passed
    assert result.outputs["report"]["center"] == [4.5, 3.5]
    np.testing.assert_array_equal(result.outputs["image"], image)
    assert np.all(result.outputs["valid_mask"] == 255)

    block.parameters["center"] = [9, 4]
    assert block.execute({"image": image}) is None
    assert "source pixel grid" in block.error
    block.parameters.update(center=[], border="constant", border_value=100_000)
    assert block.execute({"image": image}) is None
    assert "fit the source sample range" in block.error
    block.parameters.update(border_value=0, width=4096, height=4096)
    assert block.execute({"image": image}) is None
    assert "2,097,152 pixels" in block.error
