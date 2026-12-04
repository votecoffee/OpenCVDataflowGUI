"""Verify signed native detail, level geometry, padding and compatibility."""

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

transform = pytest.importorskip("skimage.transform")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/laplacian_scale_space/laplacian_scale_space.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.pyramid_laplacian", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_graph_preserves_signed_values_and_level_coordinates(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["panel"].last_result
        result = graph.blocks["pyramid"].last_result
        images = result.outputs["images"]
        assert [band.shape for band in images.levels] == [(97, 129), (58, 76), (35, 45), (21, 27)]
        for level, band in enumerate(images.levels):
            assert band.dtype == np.float64 and band.min() < 0 < band.max()
            assert band.metadata["pyramid"]["band_kind"] == "detail"
            assert band.metadata["pyramid"]["level"] == level
            assert band.metadata["ticket"] == source.payloads["image"]["ticket"]
        selected = graph.blocks["level_2"].last_result
        np.testing.assert_array_equal(selected.outputs["image"], images.levels[2])
        matrix = np.array(selected.outputs["transform"]["source_to_target"])
        np.testing.assert_allclose(matrix @ [0, 0, 1], [(129 / 45 - 1) / 2, (97 / 35 - 1) / 2, 1])
        np.testing.assert_allclose(matrix @ [22, 17, 1], [64, 48, 1])
        measurement = graph.blocks["stats"].last_result
        assert measurement.outputs["value"] == result.outputs["info"][2]["minimum"] < 0
        assert measurement.payloads["summary"]["pyramid"]["level"] == 2
        assert bool(result.graphics) == bool(selected.graphics) == (profile == "debug")
        if selected.graphics:
            view = selected.graphics["Laplacian band preview"]
            assert view.dtype == np.uint8 and view.min() < 128 < view.max()
    finally:
        graph.close()


@pytest.mark.parametrize(
    ("dtype", "mode"), [(np.float32, "float_raw"), (np.uint16, "float_scaled")]
)
def test_native_color_bands_match_and_preserve_a_parent_frame(dtype, mode):
    source = (
        np.random.default_rng(28).integers(0, 65000, (23, 35, 3), dtype=np.uint16).astype(dtype)
    )
    spatial = frame([120, 100], "inspection-camera")
    parent = np.array([[2, 0, 11], [0, 2, 9], [0, 0, 1]])
    spatial.update(image_size=[35, 23], to_root=parent.tolist())
    payload = {"spatial": spatial, "ticket": TicketClock().issue("panel")}
    block = _block(
        levels=4,
        downscale=1.65,
        border="wrap",
        interpolation="cubic",
        sample_mode=mode,
        sigma_mode="manual",
        sigma=0.8,
    )
    result = block.execute({"image": ValuePacket(ImageArray(source, "rgb"), payload)})
    assert result and result.passed, block.error
    expected = transform.pyramid_laplacian(
        source,
        max_layer=3,
        downscale=1.65,
        mode="wrap",
        order=3,
        sigma=0.8,
        preserve_range=mode == "float_raw",
        channel_axis=-1,
    )
    for actual, native in zip(result.outputs["images"].levels, expected, strict=True):
        assert actual.dtype == native.dtype and actual.color_format == "rgb"
        np.testing.assert_array_equal(actual, native)
        pyramid = actual.metadata["pyramid"]
        assert pyramid["representation"] == "laplacian_scale_space"
        np.testing.assert_allclose(
            actual.metadata["spatial"]["to_root"],
            parent @ np.array(pyramid["to_largest"]),
        )


@pytest.mark.parametrize(("border", "smooth_mode"), [("edge", "nearest"), ("symmetric", "reflect")])
def test_documented_padding_aliases_keep_signed_residuals_at_every_scale(border, smooth_mode):
    image = np.arange(15 * 25, dtype=np.uint16).reshape(15, 25)
    block = _block(border=border, levels=3, downscale=1.5, sigma_mode="manual", sigma=1.0)
    result = block.execute({"image": image})
    assert result and result.passed, block.error
    current = image.astype(np.float64)
    levels = result.outputs["images"].levels
    for index, band in enumerate(levels):
        smoothed = gaussian_filter(current, sigma=1, mode=smooth_mode)
        np.testing.assert_allclose(band, current - smoothed, atol=1e-12, rtol=0)
        if index + 1 < len(levels):
            current = transform.resize(
                smoothed,
                levels[index + 1].shape,
                mode=border,
                anti_aliasing=False,
                preserve_range=True,
            )


def test_scale_space_set_is_rejected_by_the_opencv_reconstructor():
    image = np.arange(35 * 47, dtype=np.uint16).reshape(35, 47)
    result = _block().execute({"image": image})
    assert result and result.passed
    restore = builtin_registry().create("cv.reconstruct_laplacian_pyramid")
    assert restore.execute({"images": result.outputs["images"]}) is None
    assert "no coarse base" in restore.error
