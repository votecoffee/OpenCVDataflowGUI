"""Check the SART graph, native update, and detector and source coordinates."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame, packet_for
from opencv_dataflow.run_profiles import PROFILES
from opencv_dataflow.tickets import TicketClock

transform = pytest.importorskip("skimage.transform")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/sart_reconstruction/sart_reconstruction.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.iradon_sart", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_sparse_view_graph_reduces_residual_and_preserves_grids(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["phantom"].last_result
        forward = graph.blocks["radon"].last_result
        reconstruction = graph.blocks["sart"].last_result
        measured = graph.blocks["error"].last_result
        expected = np.asarray(source.outputs["image"])
        image = np.asarray(reconstruction.outputs["image"])
        assert expected.dtype == image.dtype == np.float32 and image.shape == (64, 64)
        image_context = reconstruction.payloads["image"]
        assert image_context["spatial"] == source.payloads["image"]["spatial"]
        assert image_context["ticket"] == source.payloads["image"]["ticket"]
        detector_context = forward.payloads["projection"]
        for port in ("reprojection", "residual"):
            assert reconstruction.payloads[port]["spatial"] == detector_context["spatial"]
            assert reconstruction.payloads[port]["ticket"] == detector_context["ticket"]

        samples = np.asarray(forward.outputs["projection"], dtype=np.float64)
        predicted = np.asarray(reconstruction.outputs["reprojection"])
        residual = np.asarray(reconstruction.outputs["residual"])
        np.testing.assert_array_equal(residual, samples - predicted)
        trend = [entry["reprojection_rmse"] for entry in reconstruction.outputs["info"]["history"]]
        assert len(trend) == 4 and trend[0] > trend[-1]
        assert trend[-1] == pytest.approx(np.sqrt(np.mean(residual**2)))
        assert trend[-1] < 3000
        support = reconstruction.outputs["support_mask"] != 0
        rmse = np.sqrt(np.mean((image[support].astype(np.float64) - expected[support]) ** 2))
        assert measured.outputs["value"] == pytest.approx(rmse)
        assert rmse < 850
        assert bool(reconstruction.graphics) == (profile == "debug")
    finally:
        graph.close()


def test_wired_shifts_match_native_sart_and_residual_preserves_signed_samples():
    side = 18
    sinogram = np.arange(side * 4, dtype=np.float32).reshape(side, 4) * 0.25
    initial = np.linspace(1, 2, side**2, dtype=np.float32).reshape(side, side)
    original = initial.copy()
    shifts, angles = [-0.35, 0.75, 1.0, -1.25], [0, 27, 75, 135]
    block = _block(
        angle_degrees=angles,
        iterations=2,
        projection_shifts=[0] * 4,
        working_depth="float32",
        relaxation=0.12,
        clip=[0, 40],
        reprojection="final",
    )
    block.run_profile = replace(PROFILES["lean"], input_previews=True)
    result = block.execute({"sinogram": sinogram, "initial": initial, "projection_shifts": shifts})
    assert result and result.passed, block.error
    np.testing.assert_array_equal(initial, original)
    np.testing.assert_array_equal(block.last_inputs["initial"], original)
    expected = original.copy()
    shift_array = np.array(shifts, dtype=np.float32)
    for _ in range(2):
        expected = transform.iradon_sart(
            sinogram,
            theta=angles,
            image=expected,
            projection_shifts=shift_array,
            clip=[0, 40],
            relaxation=0.12,
            dtype=np.float32,
        )
    np.testing.assert_array_equal(result.outputs["image"], expected)
    mask = result.outputs["support_mask"] != 0
    centered = transform.radon(np.where(mask, expected, 0), theta=angles, preserve_range=True)
    rows = np.arange(side, dtype=np.float64)
    predicted = np.column_stack(
        [
            np.interp(rows + shift, rows, column, left=0, right=0)
            for shift, column in zip(shift_array, centered.T, strict=True)
        ]
    ).astype(np.float32)
    np.testing.assert_array_equal(result.outputs["reprojection"], predicted)
    residual = result.outputs["residual"]
    np.testing.assert_array_equal(residual, sinogram.astype(np.float64) - predicted)
    info = result.outputs["info"]
    assert info["initial_used"]
    assert info["history"][0]["reprojection_rmse"] is None
    assert info["history"][1]["reprojection_rmse"] == pytest.approx(np.sqrt(np.mean(residual**2)))


def test_circular_crop_places_reconstruction_on_camera_frame_with_explicit_seed_alignment():
    image = np.zeros((20, 33), np.uint16)
    image[7:12, 14:19] = 800
    ticket = TicketClock().issue("phantom")
    forward = builtin_registry().create(
        "skimage.radon", parameters={"circle_crop": True, "angle_step": 10, "maximum_peaks": 0}
    )
    projection = forward.execute(
        {"image": ValuePacket(image, {"spatial": frame([33, 20], "camera"), "ticket": ticket})}
    )
    assert projection and projection.passed, forward.error
    initial = ValuePacket(
        np.zeros((20, 20), np.float32), {"spatial": frame([20, 20], "independent")}
    )
    inputs = {"sinogram": packet_for(projection, "projection"), "initial": initial}
    block = _block(iterations=1, reprojection="off")
    assert block.execute(inputs) is None
    assert "different grid" in block.error
    block.parameters["initial_alignment"] = "pixel_grid"
    result = block.execute(inputs)
    assert result and result.passed, block.error
    context = result.payloads["image"]
    assert context["ticket"] == ticket and context["spatial"]["root_id"] == "camera"
    assert context["spatial"]["image_size"] == [20, 20]
    np.testing.assert_array_equal(context["spatial"]["to_root"], [[1, 0, 7], [0, 1, 0], [0, 0, 1]])
    assert result.payloads["support_mask"]["spatial"] == context["spatial"]
    assert result.outputs["reprojection"] is result.outputs["residual"] is NO_VALUE
    assert result.outputs["info"]["history"][0]["reprojection_rmse"] is None


def test_limits_reject_oversized_work_and_invalid_shifts_before_native_execution(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid inputs reached native SART")

    monkeypatch.setattr(transform, "iradon_sart", unexpected)
    block = _block(iterations=16)
    assert block.execute({"sinogram": np.zeros((512, 180), np.float32)}) is None
    assert "work limit" in block.error
    assert (
        block.execute({"sinogram": np.zeros((16, 3), np.float32), "projection_shifts": [1, 2]})
        is None
    )
    assert "one shift" in block.error


def test_cancellation_does_not_publish_partially_reconstructed_image(monkeypatch):
    interrupted = False

    def stop_after_native_call(samples, *, image, **kwargs):
        nonlocal interrupted
        image[...] = 1
        interrupted = True
        return image

    monkeypatch.setattr(transform, "iradon_sart", stop_after_native_call)
    block = _block()
    result = block.execute(
        {"sinogram": np.zeros((16, 3), np.float32)}, cancelled=lambda: interrupted
    )
    assert result and not result.passed
    assert result.outputs["image"] is NO_VALUE
    assert result.outputs["info"] == {"status": "cancelled", "history": []}
