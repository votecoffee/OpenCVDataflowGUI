"""Verify native reconstruction, source placement, and sinogram contracts."""

import copy
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame, packet_for
from opencv_dataflow.tickets import TicketClock

transform = pytest.importorskip("skimage.transform")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/filtered_back_projection/filtered_back_projection.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.iradon", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_phantom_reconstructs_on_source_grid_and_measures_error(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["phantom"].last_result
        reconstruction = graph.blocks["reconstruct"].last_result
        measured = graph.blocks["error"].last_result
        expected = source.outputs["image"]
        image = reconstruction.outputs["image"]
        assert expected.dtype == image.dtype == np.float32 and image.shape == (96, 96)
        assert reconstruction.payloads["image"]["spatial"] == source.payloads["image"]["spatial"]
        assert reconstruction.payloads["image"]["ticket"] == source.payloads["image"]["ticket"]
        support = reconstruction.outputs["support_mask"] != 0
        assert not support[0, 0] and support[48, 48]
        assert not image[~support].any()
        delta = image.astype(np.float64) - expected
        assert np.linalg.norm(delta) / np.linalg.norm(expected) < 0.10
        rmse = np.sqrt(np.mean(delta[support] ** 2))
        assert measured.outputs["value"] == pytest.approx(rmse)
        assert rmse < 700 and 22_000 < image[45, 48] < 24_000
        assert bool(reconstruction.graphics) == (profile == "debug")
    finally:
        graph.close()


@pytest.mark.parametrize(("filter_name", "interpolation"), [("hann", "cubic"), ("none", "nearest")])
def test_imported_integer_sinogram_matches_native_filter_interpolation_and_range(
    filter_name, interpolation
):
    sinogram = np.arange(30 * 4, dtype=np.uint16).reshape(30, 4) * 47
    angles = [115, 0, 45.5, 90]
    block = _block(
        angle_degrees=angles,
        filter=filter_name,
        interpolation=interpolation,
        support="full",
        output_size=19,
        preserve_range=False,
    )
    result = block.execute({"sinogram": sinogram})
    assert result and result.passed, block.error
    expected = transform.iradon(
        sinogram,
        theta=angles,
        output_size=19,
        filter_name=None if filter_name == "none" else filter_name,
        interpolation=interpolation,
        circle=False,
        preserve_range=False,
    )
    np.testing.assert_array_equal(result.outputs["image"], expected)
    assert np.all(result.outputs["support_mask"] == 255)
    assert result.outputs["info"]["angle_degrees"] == angles


def test_tagged_rectangle_size_change_uses_effective_origin_and_parent_frame():
    image = np.zeros((20, 33), np.uint16)
    image[5:15, 12:23] = 1800
    spatial = frame([120, 80], "parent")
    matrix = np.array([[2, 0, 31], [0, 3, 9], [0, 0, 1]])
    spatial.update(image_size=[33, 20], to_root=matrix.tolist())
    ticket = TicketClock().issue("sample")
    forward = builtin_registry().create(
        "skimage.radon", parameters={"circle_crop": True, "angle_step": 10, "maximum_peaks": 0}
    )
    projection = forward.execute(
        {"image": ValuePacket(image, {"spatial": spatial, "ticket": ticket})}
    )
    assert projection and projection.passed, forward.error
    block = _block(output_size=17)
    result = block.execute({"sinogram": packet_for(projection, "projection")})
    assert result and result.passed, block.error
    assert result.outputs["image"].shape == (17, 17)
    assert result.outputs["info"]["source_offset"] == [9, 2]
    context = result.payloads["image"]
    assert context["ticket"] == ticket and context["spatial"]["root_id"] == "parent"
    expected = matrix @ np.array([[1, 0, 9], [0, 1, 2], [0, 0, 1]])
    np.testing.assert_array_equal(context["spatial"]["to_root"], expected)
    assert result.payloads["support_mask"]["spatial"] == context["spatial"]


def test_opencv_projection_and_separately_wired_axes_are_supported():
    image = np.zeros((24, 32), np.uint8)
    image[6:16, 10:20] = 50
    forward = builtin_registry().create(
        "inspect.radon_projection", parameters={"angle_step": 10, "maximum_peaks": 0}
    )
    projection = forward.execute({"image": image})
    assert projection and projection.passed, forward.error
    raw = np.asarray(projection.outputs["projection"]).copy()
    axes = projection.outputs["axes"]
    block = _block()
    result = block.execute({"sinogram": raw, "axes": axes})
    assert result and result.passed, block.error
    expected = transform.iradon(raw, theta=axes["angle_degrees"], output_size=32, circle=False)
    np.testing.assert_array_equal(result.outputs["image"], expected)
    assert not result.outputs["info"]["circle"]


def test_rejects_stretched_previews_changed_axes_and_excessive_work(monkeypatch):
    forward = builtin_registry().create("skimage.radon", parameters={"maximum_peaks": 0})
    projection = forward.execute({"image": np.ones((24, 32), np.uint8)})
    assert projection and projection.passed, forward.error

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid inputs entered native inverse Radon")

    monkeypatch.setattr(transform, "iradon", unexpected)
    block = _block()
    assert block.execute({"sinogram": packet_for(projection, "preview")}) is None
    assert "raw Projection" in block.error
    raw = packet_for(projection, "projection")
    wrong_axes = {**projection.outputs["axes"], "angle_degrees": [0]}
    assert block.execute({"sinogram": raw, "axes": wrong_axes}) is None
    assert "differ from the sinogram" in block.error

    altered = copy.deepcopy(raw)
    altered.payload["spatial"]["to_root"][0][2] = 1
    assert block.execute({"sinogram": altered}) is None
    assert "no longer match" in block.error
    block.parameters["output_size"] = 4096
    assert block.execute({"sinogram": raw}) is None
    assert "work limit" in block.error
