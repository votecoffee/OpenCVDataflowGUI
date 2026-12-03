"""Verify both skimage TV solvers and the saved comparison with OpenCV TV-L1."""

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
    / "tv_denoising"
    / "tv_denoising.json"
)


def denoiser(method, **parameters):
    return builtin_registry().create("skimage.denoise_tv_" + method, parameters=parameters)


@pytest.mark.parametrize(
    ("method", "settings", "native_settings", "weight"),
    [
        ("chambolle", {}, {}, 0.065),
        ("bregman", {"variation": "isotropic"}, {"isotropic": True}, 7.0),
        ("bregman", {"variation": "anisotropic"}, {"isotropic": False}, 7.0),
    ],
)
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_native_output_in_original_intensity_units(
    method, settings, native_settings, weight, dtype
):
    image = np.random.default_rng(51).integers(8000, 49000, (23, 29), dtype=np.uint16)
    if dtype == np.float32:
        image = image.astype(dtype) / 31337 - 0.25
    scale = 65535 if dtype == np.uint16 else 1
    native = getattr(restoration, "denoise_tv_" + method)
    original = image.copy()
    parameters = {**settings, "weight": weight, "iterations": 17, "tolerance": 5e-6}
    expected = (
        native(
            image.astype(float) / scale,
            weight=weight,
            max_num_iter=17,
            eps=5e-6,
            channel_axis=None,
            **native_settings,
        )
        * scale
    )
    block = denoiser(method, output_depth="float64", channel_axis="none", **parameters)
    result = block.execute({"image": image})
    assert result is not None, block.error
    assert result.outputs["image"].dtype == np.float64
    np.testing.assert_allclose(result.outputs["image"], expected)
    original_depth = denoiser(method, **parameters).execute({"image": image}).outputs["image"]
    assert original_depth.dtype == dtype
    if dtype == np.uint16:
        expected = np.rint(expected).clip(0, scale)
    np.testing.assert_array_equal(original_depth, expected.astype(dtype))
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("method", ["chambolle", "bregman"])
def test_color_keeps_alpha_grid_ticket_and_unselected_pixels(method):
    rng = np.random.default_rng(16)
    image = ImageArray(rng.integers(0, 65536, (13, 11, 4), dtype=np.uint16), "rgba")
    mask = np.full((13, 11), 255, dtype=np.uint8)
    mask[4, 5] = 0
    spatial = frame([11, 13], "camera")
    ticket = TicketClock().issue("camera")
    region = {
        "model": "image_region_v1",
        "image_size": [11, 13],
        "shape": "rectangle",
        "rectangle": [3, 4, 4, 5],
        "coordinate_context": spatial,
    }
    block = denoiser(method, channel_axis="last", iterations=12)
    result = block.execute(
        {
            "image": ValuePacket(image, {"spatial": spatial, "ticket": ticket}),
            "mask": mask,
            "region": region,
        }
    )
    assert result is not None, block.error
    output = result.outputs["image"]
    assert output.color_format == "rgba"
    np.testing.assert_array_equal(output[..., 3], image[..., 3])
    selected = np.zeros(mask.shape, dtype=bool)
    selected[4:9, 3:7] = mask[4:9, 3:7] != 0
    np.testing.assert_array_equal(output[~selected], image[~selected])

    native = getattr(restoration, "denoise_tv_" + method)
    for channel in range(3):
        expected = native(
            np.asarray(image[..., channel], dtype=np.float64) / 65535,
            weight=block.parameters["weight"],
            eps=block.parameters["tolerance"],
            max_num_iter=12,
        )
        np.testing.assert_array_equal(
            output[..., channel][selected], np.rint(expected[selected] * 65535).clip(0, 65535)
        )
    assert result.payloads["image"]["spatial"] == spatial
    assert ticket_key(result.payloads["image"]["ticket"]) == ticket_key(ticket)
    assert block_entry(block).path == ("scikit-image", "Restoration")


@pytest.mark.parametrize(
    ("image", "settings", "match"),
    [
        (np.zeros((768, 1024, 3), np.uint8), {"iterations": 200}, "work exceeds"),
        (np.zeros((1, 20), np.uint8), {}, "2×2"),
        (np.zeros((4, 5, 3), np.uint8), {"channel_axis": "none"}, "Channel axis"),
        (np.full((4, 5), np.nan), {}, "finite"),
        (np.zeros((4, 5), np.int32), {}, "depth"),
        (np.zeros((4, 5), np.uint8), {"weight": 0}, "Weight"),
        (np.zeros((4, 5), np.uint8), {"tolerance": 0}, "Tolerance"),
    ],
)
def test_invalid_input_and_work_budget_are_contained(image, settings, match, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid TV input reached native solver")

    monkeypatch.setattr(restoration, "denoise_tv_bregman", unexpected)
    block = denoiser("bregman", **settings)
    assert block.execute({"image": image}) is None
    assert match in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_public_comparison_reduces_noise_and_retains_known_edge(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        clean = graph.blocks["clean"].last_result.outputs["image"].astype(float)
        noisy = graph.blocks["noisy"].last_result.outputs["image"].astype(float)
        noisy_mse = np.mean((noisy - clean) ** 2)
        assert noisy_mse >= 160
        assert np.mean(clean[10:80, 64] - clean[10:80, 63]) == 124
        for key, minimum_step in [("chambolle", 105), ("bregman", 87), ("tvl1", 105)]:
            output = graph.blocks[key].last_result.outputs["image"].astype(float)
            mse = float(np.mean((output - clean) ** 2))
            measured = graph.blocks[key + "_mse"].last_result.outputs["value"]
            assert measured == pytest.approx(mse)
            assert mse < 0.15 * noisy_mse
            assert np.mean(output[10:80, 64] - output[10:80, 63]) >= minimum_step
    finally:
        graph.close()
