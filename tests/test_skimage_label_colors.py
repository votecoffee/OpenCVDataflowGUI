"""Check label rendering against the native kernel and the saved project."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import skimage_label_colors
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

color = pytest.importorskip("skimage.color")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/label_coloring/label_coloring.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.label2rgb", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_example_preserves_ids_and_means_in_both_profiles(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        input_labels = graph.blocks["labels"].last_result
        labels = np.asarray(input_labels.outputs["image"])
        underlay = np.asarray(graph.blocks["underlay"].last_result.outputs["image"])
        overlay = graph.blocks["overlay"].last_result
        average = graph.blocks["average"].last_result
        background = labels == 0
        gray_rgb = np.broadcast_to(underlay[..., None], (*labels.shape, 3))
        for result in (overlay, average):
            assert result.outputs["image"].shape == (*labels.shape, 3)
            assert result.outputs["labels"].dtype == labels.dtype == np.uint16
            np.testing.assert_array_equal(result.outputs["labels"], labels)
            np.testing.assert_array_equal(result.outputs["image"][background], gray_rgb[background])
            assert result.payloads["image"]["spatial"] == input_labels.payloads["image"]["spatial"]
            assert result.payloads["image"]["ticket"] == input_labels.payloads["image"]["ticket"]
            assert result.outputs["info"]["foreground_labels"] == 3
        assert not np.array_equal(overlay.outputs["image"], gray_rgb)
        for label in (7, 300, 62_000):
            selection = labels == label
            expected = round(float(underlay[selection].mean()))
            np.testing.assert_allclose(average.outputs["image"][selection], expected, atol=1)
        measured = graph.blocks["measure"].last_result.outputs["collection"]
        assert [item["id"] for item in measured["items"]] == [7, 300, 62_000]
    finally:
        graph.close()


def test_sparse_signed_overlay_matches_native_color_and_preserves_source():
    labels = np.array([[-32768, 42, 2**31 - 1], [2**31 - 1, 42, -32768]], np.int32)
    dense = np.array([[1, 0, 2], [2, 0, 1]])
    bgra = np.array([[[12, 40, 112, 30], [85, 255, 63, 0], [179, 19, 61, 255]]] * 2, dtype=np.uint8)
    palette = [[0.3, 0.7, 0.2], [0.9, 0.6, 0.0]]
    background = [0.25, 0.5, 0.75]
    block = _block(
        background_label=42,
        background_mode="paint",
        background_color=background,
        palette="custom",
        custom_colors=palette,
        label_opacity=0.4,
        image_opacity=0.65,
        saturation=0.5,
        color_order="rgb",
        pixel_depth="float64",
    )
    result = block.execute({"labels": labels, "image": ImageArray(bgra, "bgra")})
    assert result and result.passed, block.error
    expected = color.label2rgb(
        dense,
        bgra[..., 2::-1].astype(np.float32) / 255,
        colors=palette,
        alpha=0.4,
        bg_color=background,
        image_alpha=0.65,
        saturation=0.5,
    )
    actual = result.outputs["image"]
    assert actual.dtype == np.float64 and image_format(actual) == "rgb"
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    np.testing.assert_array_equal(result.outputs["labels"], labels)
    assert result.outputs["info"]["foreground_pixels"] == 4


def test_palette_no_background_keeps_final_rank_when_all_256_uint8_ids_are_present():
    labels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    block = _block(
        background_label=-1,
        palette="custom",
        custom_colors=[[1, 0, 0], [0, 1, 0]],
        label_opacity=0,
        color_order="rgb",
    )
    result = block.execute({"labels": labels})
    assert result and result.passed, block.error
    image = result.outputs["image"].reshape(-1, 3)
    assert np.all(image[::2] == [255, 0, 0])
    assert np.all(image[1::2] == [0, 255, 0])
    np.testing.assert_array_equal(result.outputs["labels"], labels)


def test_average_rgb_keeps_background_or_paints_it_and_outputs_uint16():
    labels = np.array([[0, 7], [0, 7]], dtype=np.int16)
    image = np.array([[[0, 0.25, 0.5], [0.25, 0.5, 1]], [[1, 1, 1], [0.75, 0.5, 0]]])
    block = _block(mode="avg", color_order="rgb", pixel_depth="uint16")
    result = block.execute({"labels": labels, "image": ImageArray(image, "rgb")})
    assert result and result.passed, block.error
    expected = image.copy()
    expected[:, 1] = 0.5
    result_image = result.outputs["image"]
    assert result_image.dtype == np.uint16
    np.testing.assert_array_equal(result_image, np.rint(expected * 65535).astype(np.uint16))
    block.parameters.update(background_mode="paint", background_color=[0.25, 0.5, 1])
    result = block.execute({"labels": labels, "image": ImageArray(image, "rgb")})
    assert result and result.passed, block.error
    expected[:, 0] = [0.25, 0.5, 1]
    np.testing.assert_array_equal(
        result.outputs["image"], np.rint(expected * 65535).astype(np.uint16)
    )


def test_underlay_registration_and_invalid_inputs(monkeypatch):
    labels = np.arange(6, dtype=np.int32).reshape(2, 3)
    label_ticket = TicketClock().issue("labels")
    context = {"spatial": frame([3, 2], "labels"), "ticket": label_ticket}
    tagged = ValuePacket(labels, context)
    underlay = ValuePacket(np.full((2, 3), 20, np.uint8), {"spatial": frame([3, 2], "underlay")})
    block = _block(mode="avg")
    assert block.execute({"labels": tagged}) is None
    assert "require an underlay" in block.error
    assert block.execute({"labels": tagged, "image": underlay}) is None
    assert "different frame" in block.error
    block.parameters["alignment"] = "pixel_grid"
    result = block.execute({"labels": tagged, "image": underlay})
    assert result and result.passed, block.error
    assert result.payloads["image"]["ticket"] == label_ticket
    assert result.payloads["image"]["spatial"] == context["spatial"]
    assert block.execute({"labels": labels, "image": np.zeros((2, 3), np.float32) - 1}) is None
    assert "in [0, 1]" in block.error
    monkeypatch.setattr(skimage_label_colors, "_MAX_AVERAGE_WORK", 5)
    assert block.execute({"labels": tagged, "image": underlay}) is None
    assert "pixel-by-label work limit" in block.error
    block.parameters["custom_colors"] = [[1.1, 0, 0]]
    assert block.execute({"labels": tagged, "image": underlay}) is None
    assert "RGB triplets" in block.error
