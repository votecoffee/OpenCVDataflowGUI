"""Verify native samples and level geometry on odd and fractional grids."""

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
    / "examples/skimage tools/gaussian_pyramid/gaussian_pyramid.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.pyramid_gaussian", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_example_maps_the_level_two_centroid_to_the_source_frame(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["panel"].last_result
        result = graph.blocks["pyramid"].last_result
        assert [entry["size"] for entry in result.outputs["info"]] == [
            [97, 65],
            [61, 41],
            [39, 26],
            [25, 17],
        ]
        np.testing.assert_array_equal(result.outputs["image"], source.outputs["image"])
        assert result.outputs["image"].dtype == np.uint8
        measured = graph.blocks["component"].last_result
        assert measured.outputs["centroids"] == [[19, 12.5]]
        assert measured.payloads["centroids"]["pyramid"]["level"] == 2
        mapped = graph.blocks["mapped"].last_result
        np.testing.assert_allclose(mapped.outputs["points"], [[48, 32]], atol=1e-12)
        context = mapped.payloads["points"]
        assert context["spatial"]["root_id"] == source.payloads["image"]["spatial"]["root_id"]
        assert context["spatial"]["image_size"] == [97, 65]
        np.testing.assert_allclose(context["spatial"]["to_root"], np.eye(3), atol=1e-12)
        assert context["ticket"] == source.payloads["image"]["ticket"]
    finally:
        graph.close()


def test_linear_ramp_matches_pixel_centers_and_composes_the_incoming_frame():
    y, x = np.mgrid[:33, :55]
    image = (7.0 * x + 3.0 * y).astype(np.float64)
    spatial = frame([140, 120], "full-frame")
    matrix = np.array([[2, 0, 8], [0, 3, 6], [0, 0, 1]])
    spatial.update(image_size=[55, 33], to_root=matrix.tolist())
    ticket = TicketClock().issue("fixture")
    block = _block(downscale=1.7, levels=4, sigma_mode="manual", sigma=0, sample_mode="float_raw")
    result = block.execute({"image": ValuePacket(image, {"spatial": spatial, "ticket": ticket})})
    assert result and result.passed, block.error
    images = result.outputs["images"]
    for band in images.levels:
        height, width = band.shape
        yy, xx = np.mgrid[:height, :width]
        x_source = (xx + 0.5) * 55 / width - 0.5
        y_source = (yy + 0.5) * 33 / height - 0.5
        np.testing.assert_allclose(band, 7 * x_source + 3 * y_source, atol=1e-10, rtol=0)
        data = band.metadata
        expected = np.array(
            [[55 / width, 0, x_source[0, 0]], [0, 33 / height, y_source[0, 0]], [0, 0, 1]]
        )
        np.testing.assert_allclose(data["pyramid"]["to_largest"], expected, atol=1e-12)
        np.testing.assert_allclose(data["spatial"]["to_root"], matrix @ expected, atol=1e-12)
        assert data["ticket"] == ticket
    selector = builtin_registry().create("cv.pyramid_level", parameters={"level": "2"})
    picked = selector.execute({"images": images})
    assert picked and picked.passed, selector.error
    np.testing.assert_array_equal(picked.outputs["image"], images.levels[2])
    assert (
        picked.outputs["transform"]["source_to_target"]
        == (images.levels[2].metadata["pyramid"]["to_largest"])
    )


def test_native_scaled_pyramid_matches_every_color_level():
    rng = np.random.default_rng(20)
    source = rng.integers(0, 65536, (13, 21, 3), dtype=np.uint16)
    block = _block(downscale=1.4, levels=4, sample_mode="float_scaled", interpolation="cubic")
    result = block.execute({"image": ImageArray(source, "rgb")})
    assert result and result.passed, block.error
    expected = transform.pyramid_gaussian(
        source,
        max_layer=3,
        downscale=1.4,
        order=3,
        preserve_range=False,
        channel_axis=-1,
    )
    for actual, native in zip(result.outputs["images"].levels, expected, strict=True):
        assert actual.dtype == np.float64 and actual.color_format == "rgb"
        np.testing.assert_allclose(actual, native, atol=1e-12, rtol=0)


@pytest.mark.parametrize(("border", "smooth"), [("edge", "nearest"), ("symmetric", "reflect")])
def test_documented_border_aliases_quantize_only_at_level_output(border, smooth):
    source = np.zeros((15, 25), np.uint16)
    source[:5, :7] = 55000
    block = _block(downscale=1.5, levels=3, sigma_mode="manual", sigma=1.1, border=border)
    result = block.execute({"image": source})
    assert result and result.passed, block.error
    work = source.astype(np.float64)
    for index, band in enumerate(result.outputs["images"].levels):
        if index:
            blurred = gaussian_filter(work, sigma=1.1, mode=smooth)
            work = transform.resize(
                blurred, band.shape, order=1, mode=border, anti_aliasing=False, preserve_range=True
            )
        np.testing.assert_array_equal(band, np.rint(work).astype(np.uint16))


def test_automatic_levels_stop_at_rounded_stagnation():
    image = np.zeros((2, 3), np.uint8)
    block = _block(levels=0, downscale=1.1)
    result = block.execute({"image": image})
    assert result and len(result.outputs["images"].levels) == 1
    block.parameters["levels"] = 2
    assert block.execute({"image": image}) is None
    assert "more distinct pyramid levels" in block.error
