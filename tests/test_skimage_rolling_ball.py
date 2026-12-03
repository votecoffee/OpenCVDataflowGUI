"""Verify native rolling-ball estimates and a saved 16-bit inspection graph."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.block_xml import load_block_xml, save_block_xml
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
    / "rolling_ball"
    / "rolling_ball.json"
)


def make_block(**parameters):
    return builtin_registry().create("skimage.rolling_ball", parameters=parameters)


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("polarity", ["bright", "dark"])
def test_ball_estimate_and_signed_residual_match_native(dtype, polarity):
    y, x = np.indices((15, 17))
    sign = 1 if polarity == "bright" else -1
    image = (1024 + 2 * x + y + sign * 500 * ((x - 8) ** 2 + (y - 7) ** 2 <= 4)).astype(dtype)
    if dtype != np.uint16:
        image += 0.125
    original = image.copy()
    block = make_block(radius=5.25, foreground_polarity=polarity)
    result = block.execute({"image": image})
    assert result is not None, block.error
    expected = sign * restoration.rolling_ball(sign * image.astype(float), radius=5.25, workers=1)
    assert result.outputs["image"].dtype == np.float64
    np.testing.assert_allclose(result.outputs["background"], expected)
    np.testing.assert_allclose(result.outputs["image"], image - expected)
    assert sign * result.outputs["image"][7, 8] > 0
    np.testing.assert_array_equal(result.outputs["valid_mask"], np.full(image.shape, 255, np.uint8))
    assert result.outputs["statistics"]["kernel_shape_yx"] == [13, 13]
    assert result.outputs["preview"].dtype == np.uint8
    np.testing.assert_array_equal(image, original)


def test_ellipsoid_selection_is_output_only_and_retains_ticket_and_spatial_data():
    y, x = np.indices((15, 17))
    color = ImageArray(
        np.stack((1000 + 10 * x, 2000 + 20 * y, 4000 + 30 * x, x), -1).astype(np.uint16), "rgba"
    )
    scope = np.full((15, 17), 255, np.uint8)
    scope[5, 5] = 0
    spatial = frame([17, 15], "camera")
    ticket = TicketClock().issue("camera")
    region = {
        "model": "image_region_v1",
        "image_size": [17, 15],
        "shape": "rectangle",
        "rectangle": [5, 5, 6, 4],
        "coordinate_context": spatial,
    }
    block = make_block(kernel="ellipsoid", kernel_height=9, kernel_width=7, kernel_intensity=23)
    result = block.execute(
        {
            "image": ValuePacket(color, {"spatial": spatial, "ticket": ticket}),
            "region": region,
            "mask": scope,
        }
    )
    assert result is not None, block.error
    selected = np.zeros((15, 17), bool)
    selected[5:9, 5:11] = scope[5:9, 5:11] > 0
    luminance = color[..., :3] @ np.array([0.299, 0.587, 0.114])
    kernel = restoration.ellipsoid_kernel((9, 7), 23)
    expected = restoration.rolling_ball(luminance, kernel=kernel, workers=1)
    np.testing.assert_allclose(result.outputs["background"], np.where(selected, expected, 0))
    np.testing.assert_array_equal(result.outputs["valid_mask"], selected * 255)
    assert result.outputs["statistics"]["valid_pixels"] == 23
    for name in ("image", "background", "valid_mask", "preview"):
        assert result.payloads[name]["spatial"] == spatial
        assert ticket_key(result.payloads[name]["ticket"]) == ticket_key(ticket)


def test_native_nan_neighborhood_is_visible_in_validity_mask():
    image = np.ones((11, 11), dtype=np.float64)
    image[5, 5] = np.nan
    block = make_block(radius=2, missing_pixels="propagate_nan")
    result = block.execute({"image": image})
    assert result is not None, block.error
    native = restoration.rolling_ball(image, radius=2, nansafe=True, workers=1)
    valid = np.isfinite(image) & np.isfinite(native)
    assert valid[0, 0] and not valid[5, 4]
    np.testing.assert_array_equal(result.outputs["valid_mask"], valid * 255)
    np.testing.assert_array_equal(result.outputs["background"], np.where(valid, native, 0))
    assert not result.outputs["image"].any()


def test_ellipsoid_retains_bright_feature_in_normalized_float_image():
    image = np.full((15, 15), 0.3, dtype=np.float32)
    image[6:9, 6:9] = 0.6
    block = make_block(kernel="ellipsoid", kernel_height=13, kernel_width=13, kernel_intensity=0.1)
    result = block.execute({"image": image})
    assert result is not None, block.error
    native = restoration.rolling_ball(
        image.astype(np.float64), kernel=restoration.ellipsoid_kernel((13, 13), 0.1), workers=1
    )
    np.testing.assert_allclose(result.outputs["background"], native)
    assert result.outputs["image"][7, 7] > 0.29


@pytest.mark.parametrize(
    ("settings", "image", "match"),
    [
        ({"radius": 128}, np.zeros((100, 100), np.uint8), "budget"),
        ({"kernel": "ellipsoid", "kernel_width": 6}, np.zeros((3, 3), np.uint8), "odd"),
        ({"workers": 9}, np.zeros((3, 3), np.uint8), "Workers"),
        ({}, np.full((3, 3), np.nan), "NaN"),
        ({"missing_pixels": "propagate_nan"}, np.full((3, 3), np.inf), "intensities"),
        ({"missing_pixels": "propagate_nan"}, np.full((3, 3), np.nan), "no finite"),
    ],
)
def test_invalid_requests_stop_before_native_estimation(settings, image, match, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Rejected input reached the native rolling-ball estimator")

    monkeypatch.setattr(restoration, "rolling_ball", unexpected)
    block = make_block(**settings)
    assert block.execute({"image": image}) is None
    assert match in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_example_recovers_exact_known_spots(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        original = graph.blocks["source"].last_result.outputs["image"]
        assert original.dtype == np.uint16
        y, x = np.indices((96, 128))
        background = 12000 + 11 * x + 9 * y
        expected = (
            ((x - 38) ** 2 + (y - 29) ** 2 <= 25)
            | ((x - 84) ** 2 + (y - 55) ** 2 <= 36)
            | ((x - 97) ** 2 + (y - 23) ** 2 <= 16)
        )
        np.testing.assert_array_equal(original, background + 3000 * expected)
        assert expected.sum() == 243
        raw = graph.blocks["raw"].last_result.outputs["image"] != 0
        corrected = graph.blocks["corrected"].last_result.outputs["image"] != 0
        assert np.count_nonzero(raw & ~expected) > 2000
        np.testing.assert_array_equal(corrected, expected)
        restore = graph.blocks["restore"].last_result.outputs
        np.testing.assert_allclose(restore["background"], background, atol=35, rtol=0)
    finally:
        graph.close()


def test_toolbox_and_xml_preset_keep_kernel_settings(tmp_path):
    registry = builtin_registry()
    graph = Graph()
    target = graph.add(registry.create("skimage.rolling_ball", block_id="target"))
    preset = make_block(kernel="ellipsoid", foreground_polarity="dark", kernel_intensity=0.031)
    path = tmp_path / "dark.skimage.rolling_ball.xml"
    try:
        assert block_entry(target).path == ("scikit-image", "Restoration")
        save_block_xml(preset, path)
        load_block_xml(graph, target.id, path, registry)
        loaded = graph.blocks[target.id]
        assert loaded.parameters == preset.parameters
        assert loaded.preview_output == "preview"
    finally:
        graph.close()
