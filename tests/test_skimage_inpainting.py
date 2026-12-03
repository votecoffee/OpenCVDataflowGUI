"""Verify native biharmonic interpolation, mask scope, and saved-project replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock, ticket_key
from opencv_dataflow.toolbox import block_entry

restoration = pytest.importorskip("skimage.restoration")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "skimage tools"
    / "biharmonic_inpainting"
    / "biharmonic_inpainting.json"
)


def tool(**parameters):
    return builtin_registry().create("skimage.inpaint_biharmonic", parameters=parameters)


@pytest.mark.parametrize("split", [False, True])
def test_nonfinite_unknowns_and_edge_holes_match_native_in_source_units(split):
    y, x = np.indices((25, 31))
    image = (12500 + 42 * x + 29 * y + 2 * x**2 - y**2).astype(np.float32)
    mask = np.zeros(image.shape, np.uint8)
    mask[0:3, 3:7] = 1
    mask[14:18, 16:20] = 240
    unknown = mask != 0
    image[:3, 3:7] = np.nan
    image[14:18, 16:20] = np.inf
    original = image.copy()
    reference = np.where(unknown, 0, image).astype(np.float64)
    expected = restoration.inpaint_biharmonic(reference, unknown, split_into_regions=split)
    block = tool(split_into_regions=split, channel_axis="none", output_depth="float64")
    result = block.execute({"image": image, "mask": mask})
    assert result is not None, block.error
    output = result.outputs["image"]
    assert output.dtype == np.float64
    np.testing.assert_allclose(output, expected, atol=1e-9)
    np.testing.assert_array_equal(output[~unknown], original[~unknown])
    np.testing.assert_array_equal(result.outputs["filled_mask"], unknown * 255)
    np.testing.assert_array_equal(image, original)
    assert block_entry(block).path == ("scikit-image", "Restoration")


def test_mask_region_intersection_and_alpha_and_ticket_are_preserved():
    y, x = np.indices((16, 24))
    signal = 10000 + 124 * x + 72 * y
    image = ImageArray(
        np.stack((signal, signal + 15000, signal + 30000, 14 * x), -1).astype(np.uint16), "bgra"
    )
    mask = np.full(image.shape[:2], 255, np.uint8)
    mask[6, 7] = 0
    spatial = frame([24, 16], "sensor")
    ticket = TicketClock().issue("sensor")
    region = {
        "model": "image_region_v1",
        "image_size": [24, 16],
        "shape": "rectangle",
        "rectangle": [6, 5, 5, 4],
        "coordinate_context": spatial,
    }
    block = tool(channel_axis="last")
    result = block.execute(
        {
            "image": ValuePacket(image, {"spatial": spatial, "ticket": ticket}),
            "mask": ValuePacket(mask, {"spatial": spatial}),
            "region": region,
        }
    )
    assert result is not None, block.error
    unknown = np.zeros(mask.shape, dtype=bool)
    unknown[5:9, 6:11] = mask[5:9, 6:11] != 0
    assert unknown.sum() == 19
    colors = np.asarray(image[..., :3], dtype=np.float64)
    expected = restoration.inpaint_biharmonic(colors, unknown, channel_axis=-1)
    output = result.outputs["image"]
    assert output.dtype == np.uint16 and output.color_format == "bgra"
    np.testing.assert_array_equal(output[..., :3], np.rint(expected).astype(np.uint16))
    np.testing.assert_array_equal(output[..., 3], image[..., 3])
    np.testing.assert_array_equal(result.outputs["filled_mask"], unknown * 255)
    for name in ("image", "filled_mask"):
        assert result.payloads[name]["spatial"] == spatial
        assert ticket_key(result.payloads[name]["ticket"]) == ticket_key(ticket)


def test_pixel_grid_alignment_requires_matching_shape_and_explicit_opt_in():
    image = np.arange(64, dtype=np.uint16).reshape(8, 8)
    mask = np.eye(8, dtype=np.uint8) * 255
    inputs = {
        "image": ValuePacket(image, {"spatial": frame([8, 8], "image")}),
        "mask": ValuePacket(mask, {"spatial": frame([8, 8], "mask")}),
    }
    strict = tool()
    assert strict.execute(inputs) is None
    assert "frame differs" in strict.error
    aligned = tool(mask_alignment="pixel_grid")
    assert aligned.execute(inputs) is not None, aligned.error
    assert aligned.execute({**inputs, "mask": mask[:, :-1]}) is None
    assert "matching image dimensions" in aligned.error


@pytest.mark.parametrize(
    ("settings", "mask", "message"),
    [
        ({}, None, "identify unknown pixels"),
        ({}, np.full((200, 200), 255, np.uint8), "needs known pixels"),
        ({}, np.pad(np.ones((180, 180), np.uint8), 10), "25000 unknown pixels"),
        ({"split_into_regions": "true"}, np.eye(200, dtype=np.uint8), "on or off"),
        ({"channel_axis": "last"}, np.eye(200, dtype=np.uint8), "Channel axis"),
        (
            {"split_into_regions": True},
            np.tile(np.pad([[1]], ((0, 4), (0, 4))), (40, 40)),
            "Too many split",
        ),
    ],
)
def test_invalid_scope_and_work_limits_stop_before_native(settings, mask, message, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid repair reached the native sparse solver")

    monkeypatch.setattr(restoration, "inpaint_biharmonic", unexpected)
    block = tool(**settings)
    inputs = {"image": np.zeros((200, 200), np.uint16)}
    if mask is not None:
        inputs["mask"] = mask.astype(np.uint8)
    assert block.execute(inputs) is None
    assert message in block.error


def test_known_nonfinite_samples_fail_and_empty_mask_passes_through(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Empty mask or nonfinite known input reached the native sparse solver")

    monkeypatch.setattr(restoration, "inpaint_biharmonic", unexpected)
    image = np.linspace(-1, 1, 64, dtype=np.float32).reshape(8, 8)
    mask = np.zeros(image.shape, np.uint8)
    block = tool()
    result = block.execute({"image": image, "mask": mask})
    assert result is not None, block.error
    assert result.outputs["image"].dtype == image.dtype
    np.testing.assert_array_equal(result.outputs["image"], image)
    assert not result.outputs["filled_mask"].any()
    image[1, 1] = np.nan
    assert block.execute({"image": image, "mask": mask}) is None
    assert "Known intensity samples" in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_public_16_bit_fixture_improves_only_marked_pixels(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        damaged = graph.blocks["damaged"].last_result.outputs["image"]
        truth = graph.blocks["clean"].last_result.outputs["image"]
        y, x = np.indices((96, 128))
        expected = ((x - 38) ** 2 + (y - 30) ** 2 <= 9**2) | (
            (x >= 70) & (x < 108) & (y >= 56) & (y < 60)
        )
        assert expected.sum() == 405
        result = graph.blocks["split"].last_result.outputs
        combined = graph.blocks["combined"].last_result.outputs
        output = np.asarray(result["image"])
        assert output.dtype == np.uint16
        np.testing.assert_array_equal(result["filled_mask"], expected * 255)
        np.testing.assert_array_equal(output, combined["image"])
        np.testing.assert_array_equal(output[~expected], damaged[~expected])
        mse = np.mean((output[expected].astype(float) - truth[expected]) ** 2)
        assert np.sqrt(mse) < 18
        assert graph.blocks["error"].last_result.outputs["value"] == pytest.approx(mse)
    finally:
        graph.close()
