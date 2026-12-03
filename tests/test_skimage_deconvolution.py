"""Verify intensity units, Fourier phase, sampler repeatability, and the saved project."""

from pathlib import Path

import numpy as np
import pytest
from scipy.signal import convolve2d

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
    / "deconvolution"
    / "deconvolution.json"
)


def tool(name, **parameters):
    return builtin_registry().create("skimage." + name, parameters=parameters)


def test_richardson_lucy_matches_native_filter_epsilon_and_preserves_rgba_scope():
    source = ImageArray(
        np.random.default_rng(27).integers(20, 65536, (13, 17, 4), dtype=np.uint16), "rgba"
    )
    original = source.copy()
    mask = np.zeros(source.shape[:2], np.uint8)
    mask[3:10, 4:14] = 255
    spatial = frame([17, 13], "sensor")
    ticket = TicketClock().issue("sensor")
    block = tool(
        "richardson_lucy", iterations=4, filter_epsilon=451, clip=True, output_depth="float64"
    )
    inputs = {
        "image": ValuePacket(source, {"spatial": spatial, "ticket": ticket}),
        "mask": mask,
        "psf": [[1, 4, 2]],
    }
    result = block.execute(inputs)
    assert result is not None, block.error
    kernel = np.array([[1.0, 4.0, 2.0]]) / 7
    output = result.outputs["image"]
    assert output.dtype == np.float64 and output.color_format == "rgba"
    for index in range(3):
        image = np.asarray(source[..., index])
        expected = (
            restoration.richardson_lucy(
                image.astype(float) / 65535,
                kernel,
                num_iter=4,
                clip=True,
                filter_epsilon=451 / 65535,
            )
            * 65535
        )
        np.testing.assert_allclose(output[..., index], np.where(mask, expected, image))
    np.testing.assert_array_equal(output[..., 3], source[..., 3])
    np.testing.assert_array_equal(source, original)
    np.testing.assert_allclose(result.outputs["psf"], kernel)
    assert result.payloads["image"]["spatial"] == spatial
    assert ticket_key(result.payloads["image"]["ticket"]) == ticket_key(ticket)
    assert "spatial" not in result.payloads["psf"]
    assert block_entry(block).path == ("scikit-image", "Restoration")


def test_wiener_preserves_asymmetric_psf_phase_and_regularizer_power():
    image = np.random.default_rng(45).normal(0, 0.15, (7, 9))
    # This spatial PSF's shape also matches the real FFT spectrum shape.
    psf = np.zeros((7, 5))
    psf[3, 1:4] = [0.1, 0.65, 0.25]
    regularizer = [[1.0, 0.0, -1.0]]
    psf_impulse = np.zeros_like(image)
    psf_impulse[0, [-1, 0, 1]] = psf[3, 1:4]
    reg_impulse = np.zeros_like(image)
    reg_impulse[0, [-1, 1]] = [1, -1]
    h = np.fft.rfft2(psf_impulse)
    penalty = np.fft.rfft2(reg_impulse)
    balance = 0.037
    expected = np.fft.irfft2(
        np.fft.rfft2(image) * np.conj(h) / (np.abs(h) ** 2 + balance * np.abs(penalty) ** 2),
        s=image.shape,
        axes=(0, 1),
    )
    block = tool("wiener", balance=balance, output_depth="float64")
    result = block.execute({"image": image, "psf": psf.tolist(), "regularizer": regularizer})
    assert result is not None, block.error
    np.testing.assert_allclose(result.outputs["image"], expected, atol=1e-12)
    np.testing.assert_allclose(result.outputs["psf"], psf)


def test_seeded_wiener_matches_native_chains_for_each_color_plane():
    source = ImageArray(np.random.default_rng(84).uniform(0.1, 0.8, (12, 17, 3)), "bgr")
    psf = [[1 / 6, 4 / 6, 1 / 6]]
    block = tool(
        "unsupervised_wiener",
        seed=190,
        tolerance=8e-6,
        burnin=3,
        minimum_iterations=7,
        maximum_iterations=17,
    )
    result = block.execute({"image": source, "psf": psf})
    repeated = block.execute({"image": source, "psf": psf})
    assert result is not None and repeated is not None, block.error
    np.testing.assert_array_equal(result.outputs["image"], repeated.outputs["image"])
    assert result.outputs["chains"] == repeated.outputs["chains"]
    for index, name in enumerate("bgr"):
        expected, chain = restoration.unsupervised_wiener(
            np.asarray(source)[..., index],
            np.asarray(psf),
            clip=False,
            rng=190 + index,
            user_params={"threshold": 8e-6, "burnin": 3, "min_num_iter": 7, "max_num_iter": 17},
        )
        np.testing.assert_allclose(result.outputs["image"][..., index], expected)
        reported = result.outputs["chains"][name]
        assert reported["seed"] == 190 + index
        assert reported["iterations"] == len(chain["noise"]) - 1
        np.testing.assert_allclose(reported["noise_precision"], chain["noise"])
        np.testing.assert_allclose(reported["prior_precision"], chain["prior"])


@pytest.mark.parametrize(
    ("name", "settings", "inputs", "match"),
    [
        ("richardson_lucy", {}, {"image": np.full((12, 12), -1.0)}, "nonnegative"),
        ("richardson_lucy", {}, {"psf": [[1, 2]]}, "odd-sized"),
        ("richardson_lucy", {}, {"psf": [[0]]}, "positive weight"),
        ("wiener", {"clip": "false"}, {}, "Clip"),
        ("wiener", {}, {"regularizer": [[0]]}, "Regularizer"),
        ("wiener", {}, {"psf": [[1] * 15]}, "fit inside"),
        ("unsupervised_wiener", {"maximum_iterations": 16, "minimum_iterations": 8}, {}, "burn-in"),
        ("unsupervised_wiener", {"maximum_iterations": 20}, {}, "Minimum iterations"),
    ],
)
def test_invalid_deconvolution_requests_are_contained(name, settings, inputs, match, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid input reached the native solver")

    monkeypatch.setattr(restoration, name, unexpected)
    block = tool(name, **settings)
    assert block.execute({"image": np.ones((12, 12)), **inputs}) is None
    assert match in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_graph_restores_and_reprojects_known_blur(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        kernel = np.asarray(graph.blocks["psf"].last_result.outputs["psf"])
        assert kernel.shape == (9, 9)
        assert kernel.sum() == pytest.approx(1)
        clean = np.asarray(graph.blocks["clean"].last_result.outputs["image"], dtype=float)
        blurred = np.asarray(graph.blocks["blurred"].last_result.outputs["image"], dtype=float)
        ideal = convolve2d(clean, kernel, mode="same", boundary="wrap")
        observed_mse = np.mean((clean - blurred) ** 2)
        assert observed_mse > 300
        for name in ("lucy", "wiener", "gibbs"):
            result = graph.blocks[name].last_result.outputs
            np.testing.assert_allclose(result["psf"], kernel)
            restored = np.asarray(result["image"], dtype=float)
            mse = np.mean((clean - restored) ** 2)
            assert graph.blocks[name + "_mse"].last_result.outputs["value"] == pytest.approx(mse)
            assert mse < 0.67 * observed_mse
            reblurred = convolve2d(restored, kernel, mode="same", boundary="wrap")
            assert np.sqrt(np.mean((reblurred - ideal) ** 2)) < 1.1
    finally:
        graph.close()
