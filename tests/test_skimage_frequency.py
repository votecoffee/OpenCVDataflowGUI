"""Native filter parity, spectral selectivity, and saved-project replay."""

from pathlib import Path

import numpy as np
import pytest
from scipy.signal import get_window

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame

filters = pytest.importorskip("skimage.filters")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/edges_and_frequency/edges_and_frequency.json"
)


def block(kind, **parameters):
    return builtin_registry().create(f"skimage.{kind}", parameters=parameters)


@pytest.mark.parametrize(("axis", "native_axis"), [("magnitude", None), ("x", 1), ("y", 0)])
def test_farid_is_native_on_masked_16bit_edges(axis, native_axis):
    x, y = np.meshgrid(np.arange(41), np.arange(35))
    pixels = np.where(2 * x + y > 48, 33000, 10000).astype(np.uint16)
    mask = np.zeros(pixels.shape, dtype=np.uint8)
    mask[2:31, 4:37] = 255
    tool = block("farid", axis=axis, border="constant", border_value=10000)
    result = tool.execute({"image": pixels, "mask": mask})
    assert result is not None, tool.error
    expected = filters.farid(
        pixels.astype(np.float64),
        axis=native_axis,
        mask=mask > 0,
        mode="constant",
        cval=10000,
    )
    np.testing.assert_array_equal(result.outputs["image"], expected)
    assert not result.outputs["image"][2].any()


def test_farid_magnitude_is_consistent_on_rotated_ramps():
    y, x = np.mgrid[-24:25, -24:25]
    tool = block("farid")
    levels = []
    for theta in (0, np.pi / 4, np.pi / 2):
        pixels = 1000 + 30 * (x * np.cos(theta) + y * np.sin(theta))
        result = tool.execute({"image": pixels})
        assert result is not None, tool.error
        levels.append(result.outputs["image"][24, 24])
    assert levels[0] > 20
    np.testing.assert_allclose(levels, levels[0], rtol=1e-10)


@pytest.mark.parametrize("mode", ["low_pass", "high_pass", "band_pass"])
def test_butterworth_native_padding_and_alpha_with_selection(mode):
    rgb = np.random.default_rng(15).integers(0, 50000, (27, 33, 4), dtype=np.uint16)
    image = ImageArray(rgb, "rgba")
    spatial = frame([33, 27], "panel")
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[3:23, 6:28] = 255
    tool = block(
        "butterworth",
        mode=mode,
        cutoff=0.08,
        upper_cutoff=0.24,
        order=1.5,
        squared=False,
        padding=5,
    )
    result = tool.execute({"image": ValuePacket(image, {"spatial": spatial}), "mask": mask})
    assert result is not None, tool.error
    expected = rgb.astype(np.float64)
    for channel in range(3):
        plane = expected[..., channel]
        if mode == "band_pass":
            padded = np.pad(plane, 5, mode="edge")
            high = filters.butterworth(padded, 0.08, True, 1.5, squared_butterworth=False)
            recovered = filters.butterworth(high, 0.24, False, 1.5, squared_butterworth=False)
            filtered = recovered[5:-5, 5:-5]
        else:
            filtered = filters.butterworth(
                plane,
                0.08,
                mode == "high_pass",
                1.5,
                squared_butterworth=False,
                npad=5,
            )
        plane[mask > 0] = filtered[mask > 0]
    output = result.outputs["image"]
    np.testing.assert_allclose(output, expected, atol=1e-10)
    assert image_format(output) == "rgba"
    assert result.payloads["image"]["spatial"] == spatial


def test_butterworth_rejects_reversed_band():
    tool = block("butterworth", mode="band_pass", cutoff=0.2, upper_cutoff=0.1)
    assert tool.execute({"image": np.ones((8, 8))}) is None
    assert "Upper cutoff must exceed cutoff" in tool.error


def test_fft_window_generates_native_radial_coefficients_without_input():
    tool = block(
        "window", window="kaiser", kaiser_beta=9, width=31, height=22, interpolation="cubic"
    )
    result = tool.execute({})
    assert result is not None, tool.error
    expected = filters.window(("kaiser", 9), (22, 31), warp_kwargs={"order": 3})
    np.testing.assert_array_equal(result.outputs["window"], expected)
    assert result.outputs["image"] is NO_VALUE
    assert result.outputs["coherent_gain"] == expected.mean()


@pytest.mark.parametrize("axis", ["x", "y", "separable"])
def test_fft_window_applies_axis_taper_in_native_units(axis):
    rgba = np.full((15, 22, 4), 32000, dtype=np.uint16)
    tool = block("window", window="tukey", axes=axis, tukey_alpha=0.7)
    result = tool.execute({"image": ImageArray(rgba, "rgba")})
    assert result is not None, tool.error
    rows = get_window(("tukey", 0.7), rgba.shape[0], fftbins=False)
    columns = get_window(("tukey", 0.7), rgba.shape[1], fftbins=False)
    grid = {
        "x": np.broadcast_to(columns, rgba.shape[:2]),
        "y": np.broadcast_to(rows[:, None], rgba.shape[:2]),
        "separable": rows[:, None] * columns[None, :],
    }[axis]
    np.testing.assert_array_equal(result.outputs["window"], grid)
    expected = rgba.astype(np.float64)
    expected[..., :3] *= grid[..., None]
    np.testing.assert_array_equal(result.outputs["image"], expected)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_frequency_example(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        original = graph.blocks["frequencies"].last_result.outputs["image"]
        passed = graph.blocks["band_pass"].last_result.outputs["image"]
        bins = [4, 18, 62]
        gains = np.abs(np.fft.rfft(passed[0])[bins] / np.fft.rfft(original[0])[bins])
        assert gains[0] < 0.01 and gains[1] > 0.96 and gains[2] < 0.01
        gain = graph.blocks["window"].last_result.outputs["coherent_gain"]
        assert 0.53 < gain < 0.54
    finally:
        graph.close()
