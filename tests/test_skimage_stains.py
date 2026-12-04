"""Verify native stain units, channel provenance and the saved HDX example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.payloads import ValuePacket, frame, packet_for
from opencv_dataflow.tickets import TicketClock

color = pytest.importorskip("skimage.color")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/stain_separation/stain_separation.json"
)
PORTS = ("channel_0", "channel_1", "channel_2")


def _block(kind, **parameters):
    return builtin_registry().create(f"skimage.{kind}_stains", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_hdx_graph_reconstructs_on_source_grid_and_measures_error(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["specimen"].last_result
        separated = graph.blocks["separate"].last_result
        combined = graph.blocks["combine"].last_result
        measured = graph.blocks["error"].last_result
        original, reconstructed = source.outputs["image"], combined.outputs["image"]
        assert original.shape == reconstructed.shape == (512, 512, 3)
        assert original.dtype == reconstructed.dtype == np.uint8
        assert image_format(original) == image_format(reconstructed) == "bgr"
        assert combined.payloads["image"]["spatial"] == source.payloads["image"]["spatial"]
        assert combined.payloads["image"]["ticket"] == source.payloads["image"]["ticket"]
        assert combined.payloads["image"]["stain_reconstruction"] == "hdx"
        assert "stain_channel" not in combined.payloads["image"]
        diff = np.asarray(original, dtype=np.float64) - np.asarray(reconstructed)
        rmse = np.sqrt(np.mean(diff**2))
        assert measured.outputs["value"] == pytest.approx(rmse)
        assert 1.8 < rmse <= 2.1
        assert bool(separated.graphics) == (profile == "debug")
    finally:
        graph.close()


@pytest.mark.parametrize("matrix", _block("separate").parameter_choices["matrix"])
def test_all_basis_presets_match_paired_native_calls_and_preserve_uint16(matrix):
    rgb = np.array([[[55_000, 30_000, 50_000], [35_100, 44_100, 39_000]]], np.uint16)
    sep = _block("separate", matrix=matrix)
    separated = sep.execute({"image": ImageArray(rgb, "rgb")})
    assert separated and separated.passed, sep.error
    expected = color.separate_stains(rgb, getattr(color, f"{matrix}_from_rgb"))
    for index, port in enumerate(PORTS):
        assert separated.payloads[port]["stain_channel"]["index"] == index
        np.testing.assert_array_equal(separated.outputs[port], expected[..., index])
    combine = _block("combine")
    combined = combine.execute({port: packet_for(separated, port) for port in PORTS})
    assert combined and combined.passed, combine.error
    actual = combined.outputs["image"]
    assert actual.dtype == np.uint16 and image_format(actual) == "rgb"
    native = color.combine_stains(expected, getattr(color, f"rgb_from_{matrix}"))
    np.testing.assert_array_equal(actual, np.rint(native * 65535).astype(np.uint16))


def test_selected_planes_recover_known_concentrations_and_keep_background_white():
    expected = np.zeros((9, 12, 3))
    expected[2:5, 3:9] = [0.09, 0.02, 0.04]
    rgb = color.combine_stains(expected, color.rgb_from_hed)
    mask = np.zeros(expected.shape[:2], np.uint8)
    mask[2:5, 3:6] = 255
    expected[mask == 0] = 0
    sep = _block("separate")
    separated = sep.execute({"image": ImageArray(rgb, "rgb"), "mask": mask})
    assert separated and separated.passed, sep.error
    planes = {port: np.array(separated.outputs[port], dtype=np.float32) for port in PORTS}
    np.testing.assert_allclose(np.stack(list(planes.values()), axis=-1), expected, atol=1e-8)
    assert separated.outputs["info"]["selected_pixels"] == 9
    combine = _block("combine")
    assert combine.execute(planes) is None
    assert "Choose a matrix for untagged" in combine.error
    combine.parameters.update(matrix="hed", color_order="bgr", pixel_depth="float64")
    recombined = combine.execute(planes)
    assert recombined and recombined.passed, combine.error
    image = recombined.outputs["image"]
    assert image.dtype == np.float64 and image_format(image) == "bgr"
    np.testing.assert_allclose(image[mask != 0], rgb[mask != 0, ::-1], atol=1e-7)
    assert np.all(image[mask == 0] == 1)


def test_recombination_rejects_swapped_channels_basis_frame_and_ticket():
    sep = _block("separate", matrix="hdx")
    clock = TicketClock()
    ticket = clock.issue("first")
    source = ValuePacket(
        np.full((6, 8, 3), 145, np.uint8),
        {"spatial": frame([8, 6], "microscope"), "ticket": ticket},
    )
    separated = sep.execute({"image": source})
    assert separated and separated.passed, sep.error
    ports = {port: packet_for(separated, port) for port in PORTS}
    combine = _block("combine")
    assert combine.execute({**ports, "channel_0": ports["channel_1"]}) is None
    assert "wrong channel" in combine.error
    combine.parameters["matrix"] = "hed"
    assert combine.execute(ports) is None
    assert "Configured matrix differs" in combine.error
    combine.parameters["matrix"] = "auto"
    changed = ports["channel_1"]
    for override, error in (
        ({"ticket": clock.issue("second")}, "different tickets"),
        ({"spatial": frame([8, 6], "other microscope")}, "different coordinate frames"),
    ):
        packet = ValuePacket(changed.value, {**changed.payload, **override})
        assert combine.execute({**ports, "channel_1": packet}) is None
        assert error in combine.error


def test_rejects_wrong_color_or_float_range():
    sep = _block("separate")
    assert sep.execute({"image": ImageArray(np.ones((2, 2, 3), np.float32), "lab")}) is None
    assert "RGB or BGR" in sep.error
    assert sep.execute({"image": np.full((2, 2, 3), 255, np.float32)}) is None
    assert "in [0, 1]" in sep.error


def test_independent_mask_requires_pixel_grid_alignment():
    clock = TicketClock()
    source = ValuePacket(
        np.full((4, 5, 3), 145, np.uint8),
        {"spatial": frame([5, 4], "specimen"), "ticket": clock.issue("specimen")},
    )
    mask = ValuePacket(
        np.full((4, 5), 255, np.uint8),
        {"spatial": frame([5, 4], "mask file"), "ticket": clock.issue("mask")},
    )
    sep = _block("separate")
    assert sep.execute({"image": source, "mask": mask}) is None
    assert "different tickets" in sep.error
    sep.parameters["mask_alignment"] = "pixel_grid"
    result = sep.execute({"image": source, "mask": mask})
    assert result and result.passed, sep.error
    assert result.outputs["info"]["selected_pixels"] == 20
    assert result.payloads["channel_0"]["ticket"] == source.payload["ticket"]
