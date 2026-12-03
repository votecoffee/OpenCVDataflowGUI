"""Check wavelet coefficients, shift averaging, and the saved denoising example."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock, ticket_key

restoration = pytest.importorskip("skimage.restoration")
pytest.importorskip("pywt")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "skimage tools"
    / "wavelet_denoising"
    / "wavelet_denoising.json"
)


def run(kind, image, **parameters):
    block = builtin_registry().create("skimage." + kind, parameters=parameters)
    result = block.execute(image if isinstance(image, dict) else {"image": image})
    assert result is not None, block.error
    return result


@pytest.mark.parametrize("method", ["BayesShrink", "VisuShrink"])
@pytest.mark.parametrize("mode", ["hard", "soft"])
def test_manual_sigma_in_16_bit_source_units(method, mode):
    source = np.random.default_rng(11).integers(7000, 40500, (41, 55), dtype=np.uint16)
    params = {
        "method": method,
        "mode": mode,
        "wavelet": "sym4",
        "levels": 2,
        "sigma_mode": "manual",
        "sigma": 2690,
    }
    expected = (
        restoration.denoise_wavelet(
            source.astype(float) / 65535,
            sigma=2690 / 65535,
            wavelet="sym4",
            wavelet_levels=2,
            method=method,
            mode=mode,
        )
        * 65535
    )
    output = run("denoise_wavelet", source, output_depth="float64", **params).outputs["image"]
    assert output.dtype == np.float64
    np.testing.assert_allclose(output, expected, atol=1e-9)
    same_depth = run("denoise_wavelet", source, **params).outputs["image"]
    assert same_depth.dtype == np.uint16
    np.testing.assert_array_equal(same_depth, np.rint(expected).clip(0, 65535))


@pytest.mark.parametrize("color_space", ["channels", "YCbCr"])
@pytest.mark.parametrize("sigma_mode", ["estimate", "manual"])
def test_bgra_scope_color_order_and_payload(color_space, sigma_mode):
    source = ImageArray(np.random.default_rng(70).random((29, 35, 4)), "bgra")
    select = np.zeros(source.shape[:2], dtype=np.uint8)
    select[4:24, 3:30] = 255
    spatial = frame([35, 29], "camera")
    ticket = TicketClock().issue("camera")
    result = run(
        "denoise_wavelet",
        {"image": ValuePacket(source, {"spatial": spatial, "ticket": ticket}), "mask": select},
        color_space=color_space,
        sigma_mode=sigma_mode,
        sigma=0.125,
        channel_axis="last",
    )
    output = result.outputs["image"]
    ycbcr = color_space == "YCbCr"
    colors = np.asarray(source[..., :3])
    expected = restoration.denoise_wavelet(
        colors[..., ::-1] if ycbcr else colors,
        wavelet="db2",
        channel_axis=-1,
        convert2ycbcr=ycbcr,
        sigma=0.125 if sigma_mode == "manual" else None,
    )
    if ycbcr:
        expected = expected[..., ::-1]
    assert output.color_format == "bgra"
    np.testing.assert_array_equal(output[..., 3], source[..., 3])
    np.testing.assert_allclose(output[select != 0, :3], expected[select != 0], atol=1e-12)
    np.testing.assert_array_equal(output[select == 0], source[select == 0])
    assert result.payloads["image"]["spatial"] == spatial
    assert ticket_key(result.payloads["image"]["ticket"]) == ticket_key(ticket)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_empty_noise_estimate_preserves_constant_and_directional_inputs():
    constant = np.full((15, 21), 0.25, dtype=np.float32)
    stripes = np.broadcast_to(np.arange(21) % 2, (15, 21)).astype(np.float32)
    for source in (constant, stripes):
        result = run("denoise_wavelet", source, wavelet="haar")
        np.testing.assert_array_equal(result.outputs["image"], source)


@pytest.mark.parametrize("denoiser", ["wavelet", "tv_chambolle"])
@pytest.mark.parametrize("workers", [1, 3])
def test_cycle_spin_matches_shift_then_average_and_zero_shift(denoiser, workers):
    source = np.random.default_rng(5).random((11, 17, 3))
    if denoiser == "wavelet":
        native = restoration.denoise_wavelet
        params = {"wavelet": "db2", "sigma": 0.1}
        settings = {"sigma_mode": "manual", "sigma": 0.1}
    else:
        native = restoration.denoise_tv_chambolle
        params = {"max_num_iter": 30, "weight": 0.1, "eps": 2e-4}
        settings = {}
    pieces = []
    for y, x in product((0, 1, 2), (0, 2, 4)):
        shifted = np.roll(source, (y, x), axis=(0, 1))
        denoised = native(shifted, channel_axis=-1, **params)
        pieces.append(np.roll(denoised, (-y, -x), axis=(0, 1)))
    result = run(
        "cycle_spin",
        source,
        denoiser=denoiser,
        shift_y=2,
        shift_x=4,
        step_x=2,
        workers=workers,
        **settings,
    )
    np.testing.assert_allclose(result.outputs["image"], np.mean(pieces, axis=0), atol=1e-14)
    zero = run(
        "cycle_spin", source, denoiser=denoiser, shift_y=0, shift_x=0, workers=workers, **settings
    )
    np.testing.assert_array_equal(zero.outputs["image"], pieces[0])


def test_missing_wavelet_dependency_is_contained_and_tv_still_runs(monkeypatch):
    monkeypatch.setitem(sys.modules, "pywt", None)
    source = np.random.default_rng(5).random((17, 23))
    registry = builtin_registry()
    wavelet = registry.create("skimage.denoise_wavelet")
    assert wavelet.execute({"image": source}) is None
    assert ".[skimage]" in wavelet.error
    run("cycle_spin", source, denoiser="tv_chambolle")


@pytest.mark.parametrize(
    ("kind", "parameters", "message"),
    [
        ("denoise_wavelet", {"wavelet": "db8"}, "levels do not fit"),
        ("denoise_wavelet", {"color_space": "YCbCr"}, "RGB/BGR"),
        ("cycle_spin", {"shift_y": 15, "shift_x": 15}, "work exceeds"),
        ("cycle_spin", {"workers": 5}, "Workers"),
    ],
)
def test_invalid_options_do_not_invoke_the_native_solver(kind, parameters, message, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid input reached the native solver")

    monkeypatch.setattr(restoration, "denoise_wavelet", unexpected)
    monkeypatch.setattr(restoration, "cycle_spin", unexpected)
    block = builtin_registry().create("skimage." + kind, parameters=parameters)
    assert block.execute({"image": np.ones((16, 16), dtype=np.uint8)}) is None
    assert message in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_public_wavelet_fixture_improves_known_image(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        source = graph.blocks["noisy"].last_result.outputs["image"].astype(float)
        truth = graph.blocks["clean"].last_result.outputs["image"].astype(float)
        errors = {}
        for name in ("bayes", "visu", "cycled"):
            restored = graph.blocks[name].last_result.outputs["image"]
            assert restored.dtype == np.uint8
            errors[name] = float(np.mean((restored.astype(float) - truth) ** 2))
            measured = graph.blocks[name + "_mse"].last_result.outputs["value"]
            assert measured == pytest.approx(errors[name])
            assert errors[name] < 0.4 * np.mean((source - truth) ** 2)
        assert errors["cycled"] < 0.75 * errors["bayes"]
    finally:
        graph.close()
