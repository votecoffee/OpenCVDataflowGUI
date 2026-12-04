"""Verify sinogram geometry and intensity using known projections and native parity."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

transform = pytest.importorskip("skimage.transform")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/radon_projection/radon_projection.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.radon", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_phantom_cardinal_profiles_match_independent_sums_and_opencv(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["phantom"].last_result
        skimage = graph.blocks["skimage"].last_result
        opencv = graph.blocks["opencv"].last_result
        image = source.outputs["image"]
        assert image.dtype == np.uint16
        projection = skimage.outputs["projection"]
        axes = skimage.outputs["axes"]
        assert projection.shape == (136, 60)
        assert projection.dtype == np.float64
        assert axes["angle_degrees"] == list(range(0, 180, 3))
        assert axes["origin"] == [48, 48]
        assert axes["source_spatial"] == source.payloads["image"]["spatial"]
        assert skimage.payloads["projection"]["spatial"]["image_size"] == [60, 136]
        assert skimage.payloads["projection"]["ticket"] == source.payloads["image"]["ticket"]
        assert skimage.payloads["projection"]["radon_axes"] == axes

        detector_center = -axes["distance_start_pixels"]
        expected = np.zeros((136, 2))
        expected[detector_center + np.arange(96) - 48, 0] = image.sum(axis=0)
        expected[detector_center + 48 - np.arange(96), 1] = image.sum(axis=1)
        assert expected[:, 0].sum() == expected[:, 1].sum() == 4_028_000
        for result in (skimage, opencv):
            np.testing.assert_allclose(
                result.outputs["projection"][:, [0, 30]], expected, atol=1e-8, rtol=0
            )
        reference = opencv.outputs["projection"]
        error = np.linalg.norm(projection - reference) / np.linalg.norm(reference)
        assert error < 0.01
    finally:
        graph.close()


def test_explicit_angles_keep_order_and_use_native_integer_scaling_after_mask():
    image = np.arange(25 * 34, dtype=np.uint16).reshape(25, 34) * 61
    mask = np.zeros(image.shape, np.uint8)
    mask[5:20, 6:27] = 255
    angles = [90, 21.5, 0, -39]
    spatial = frame([34, 25], "phantom")
    ticket = TicketClock().issue("phantom")
    incoming = ValuePacket(image, {"spatial": spatial, "ticket": ticket})
    block = _block(angle_degrees=angles, preserve_range=False, maximum_peaks=0)
    result = block.execute({"image": incoming, "mask": ValuePacket(mask, {"spatial": spatial})})
    assert result and result.passed, block.error
    masked = np.where(mask, image, 0)
    native = transform.radon(masked, theta=angles, circle=False, preserve_range=False)
    np.testing.assert_array_equal(result.outputs["projection"], native)
    np.testing.assert_array_equal(result.outputs["image"], image)
    assert result.outputs["axes"]["angle_degrees"] == angles
    assert result.payloads["axes"]["ticket"] == ticket
    assert result.payloads["preview"]["spatial"] == result.payloads["projection"]["spatial"]


def test_circle_support_uses_effective_rotation_center_for_odd_rectangular_source():
    image = np.zeros((20, 33), np.float32)
    image[7, 19] = 0.75
    image[0, 7] = 100
    image[19, 32] = 200
    block = _block(circle_crop=True, angle_degrees=[0, 90], maximum_peaks=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = block.execute({"image": image})
    assert result and result.passed, block.error
    axes = result.outputs["axes"]
    assert axes["origin"] == [17, 10]
    assert axes["distance_count"] == 20
    columns = result.outputs["projection"]
    assert columns.dtype == np.float32
    np.testing.assert_allclose(columns.sum(axis=0), [0.75, 0.75], atol=1e-7)
    np.testing.assert_array_equal(
        np.argmax(columns, axis=0) + axes["distance_start_pixels"], [2, 3]
    )
    peaks = result.outputs["peaks"]["items"]
    assert len(peaks) == result.outputs["collection"]["count"] == 2
    for peak in peaks:
        points = np.asarray(peak["segment"])
        np.testing.assert_allclose(
            (points - axes["origin"]) @ peak["normal_xy"], peak["distance_pixels"], atol=1e-10
        )


def test_invalid_options_and_rotation_budget_are_reported_before_native_call(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid inputs entered native Radon")

    monkeypatch.setattr(transform, "radon", unexpected)
    image = np.zeros((420, 400), np.uint8)
    for parameters, expected in (
        ({"angle_degrees": [True]}, "angles in degrees"),
        ({"preserve_range": 1}, "on or off"),
        ({"angle_step": 0.2}, "rotation budget"),
    ):
        block = _block(**parameters)
        assert block.execute({"image": image}) is None
        assert expected in block.error
