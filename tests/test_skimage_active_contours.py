"""Native parity, seed validation, and saved-graph checks for 2D active contours."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

segmentation = pytest.importorskip("skimage.segmentation")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/active_contours/active_contours.json"
)


def block(name, **parameters):
    return builtin_registry().create("skimage." + name, parameters=parameters)


@pytest.mark.parametrize("boundary", ["periodic", "fixed-free"])
def test_snake_coordinates_and_rasterization_match_native(boundary):
    y, x = np.indices((29, 43))
    red = (((x - 18) ** 2 + (y - 14) ** 2) < 64).astype(np.uint8) * 240
    rgb = np.stack((red, red // 2, red // 4), axis=-1)
    rgba = ImageArray(np.dstack((rgb, np.full(red.shape, 17, dtype=np.uint8))), "rgba")
    seed = np.array([[27, 16], [21, 23], [12, 21], [9, 14], [12, 7], [22, 7]])
    tool = block("active_contour", samples=0, gamma=0.1, boundary_condition=boundary)
    points = np.vstack((seed, seed[0])) if boundary == "periodic" else seed
    result = tool.execute({"image": rgba, "points": points.tolist()})
    assert result is not None, tool.error
    expected = segmentation.active_contour(
        rgb, seed[:, ::-1], gamma=0.1, boundary_condition=boundary, max_num_iter=250
    )[:, ::-1]
    np.testing.assert_allclose(result.outputs["points"], expected)
    np.testing.assert_array_equal(result.outputs["image"], rgba)
    assert result.outputs["image"].color_format == "rgba"
    if boundary == "periodic":
        mask = np.zeros(red.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(expected * 256).astype(np.int32)], 255, shift=8)
        np.testing.assert_array_equal(result.outputs["mask"], mask)
    else:
        np.testing.assert_array_equal(result.outputs["points"][0], seed[0])
        assert result.outputs["mask"] is NO_VALUE
    assert result.drawings["refined"].objects[0].closed == (boundary == "periodic")


@pytest.mark.parametrize("initializer", ["mask", "level_set"])
def test_chan_vese_mask_level_set_and_energy_match_native(initializer):
    y, x = np.indices((31, 41))
    object_pixels = ((x - 21) / 10) ** 2 + ((y - 15) / 7) ** 2 < 1
    samples = np.where(object_pixels, 200, 32).astype(np.uint16)
    bgr = np.stack((samples, samples * 2, samples * 3), axis=-1)
    image = ImageArray(bgr, "bgr")
    seed = (x - 21) ** 2 + (y - 15) ** 2 <= 11**2
    signed = distance_transform_edt(seed) - distance_transform_edt(~seed)
    supplied = seed.astype(np.uint8) * 255 if initializer == "mask" else signed
    tool = block("chan_vese", diagnostics=True, max_num_iter=35, mu=0.13, dt=1)
    result = tool.execute({"image": image, initializer: supplied})
    assert result is not None, tool.error
    luminance = np.einsum("ijk,k->ij", bgr, (0.114, 0.587, 0.299))
    mask, level_set, energies = segmentation.chan_vese(
        luminance, init_level_set=signed, mu=0.13, dt=1, max_num_iter=35, extended_output=True
    )
    np.testing.assert_array_equal(result.outputs["mask"], mask.astype(np.uint8) * 255)
    np.testing.assert_allclose(result.outputs["level_set"], level_set)
    np.testing.assert_allclose(result.outputs["energy"], energies)
    assert result.outputs["info"]["iterations"] == len(energies)
    assert result.outputs["info"]["initializer"] == initializer


def test_frame_and_ticket_guards_and_explicit_raster_alignment():
    clock = TicketClock()
    spatial = frame([12, 10], "source")
    image = ValuePacket(
        np.zeros((10, 12), np.uint8), {"spatial": spatial, "ticket": clock.issue("image")}
    )
    seed = np.zeros((10, 12), np.uint8)
    seed[2:5, 2:5] = 255
    payload = {"spatial": frame([12, 10], "other"), "ticket": clock.issue("markers")}
    chan = block("chan_vese", max_num_iter=2)
    assert chan.execute({"image": image, "mask": ValuePacket(seed, payload)}) is None
    assert "coordinate frame" in chan.error
    assert (
        chan.execute({"image": image, "mask": ValuePacket(seed, {**payload, "spatial": spatial})})
        is None
    )
    assert "different ticket" in chan.error
    chan = block("chan_vese", seed_alignment="pixel_grid", max_num_iter=2)
    result = chan.execute({"image": image, "mask": ValuePacket(seed, payload)})
    assert result is not None, chan.error
    assert result.payloads["mask"]["spatial"] == spatial
    assert result.payloads["mask"]["ticket"] == image.payload["ticket"]
    assert result.outputs["level_set"] is NO_VALUE
    assert result.outputs["energy"] is NO_VALUE


def test_invalid_initializations_and_bounded_work():
    image = np.zeros((12, 12), np.uint8)
    snake = block("active_contour", samples=0, boundary_condition="free")
    assert snake.execute({"image": image, "points": [[0, 1], [1, 1], [2, 1]]}) is None
    assert "ordered list" in snake.error
    snake = block("active_contour", samples=512, max_num_iter=2500)
    assert snake.execute({"image": image, "points": [[1, 1], [8, 2], [3, 9]]}) is None
    assert "work limit" in snake.error
    chan = block("chan_vese")
    assert chan.execute({"image": image, "level_set": image.astype(float)}) is None
    assert "positive and negative" in chan.error
    assert chan.execute({"image": image, "mask": np.ones_like(image)}) is None
    assert "inside and outside" in chan.error
    assert chan.execute({"image": np.zeros((600, 600), np.uint8)}) is None
    assert "work limit" in chan.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_active_contour_comparison_improves_iou(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        truth = cv2.imread(str(PROJECT.parent / "assets/truth.png"), cv2.IMREAD_GRAYSCALE) != 0

        def iou(mask):
            positive = mask != 0
            return (positive & truth).sum() / (positive | truth).sum()

        seed = graph.blocks["seed"].last_result.outputs["mask"]
        snake = graph.blocks["snake"].last_result
        vese = graph.blocks["vese"].last_result
        assert iou(seed) < 0.85
        assert iou(snake.outputs["mask"]) > 0.96
        assert iou(vese.outputs["mask"]) > 0.98
        np.testing.assert_array_equal(vese.outputs["level_set"] > 0, vese.outputs["mask"] > 0)
        assert snake.outputs["image"].dtype == vese.outputs["image"].dtype == np.uint16
        assert bool(snake.drawings) == (profile == "debug")
        assert bool(vese.drawings) == (profile == "debug")
    finally:
        graph.close()
