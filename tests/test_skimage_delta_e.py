"""Check the native Delta E kernels, sample alignment and inspection preview."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import skimage_delta_e
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.color_measurement import delta_e_2000
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

color = pytest.importorskip("skimage.color")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/delta_e_inspection/delta_e_inspection.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.delta_e", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_chart_checks_over_limit_area_and_keeps_sample_ticket(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        compare = graph.blocks["compare"]
        result = compare.last_result
        assert all(block.state == "pass" for block in graph.processing_blocks())
        sample = graph.blocks["sample"].last_result
        mask = np.zeros((96, 144), np.uint8)
        mask[24:48, 94:118] = 255
        np.testing.assert_array_equal(result.outputs["over_limit_mask"], mask)
        assert result.outputs["map"].dtype == np.float64
        assert result.outputs["map"][20, 20] == pytest.approx(1.100685, abs=0.0001)
        assert result.outputs["maximum"] == pytest.approx(29.87737, abs=0.0001)
        assert result.outputs["statistics"]["over_limit_pixels"] == 576
        assert result.outputs["statistics"]["over_limit_fraction"] == pytest.approx(576 / 13824)
        assert result.payloads["map"]["spatial"] == sample.payloads["image"]["spatial"]
        assert result.payloads["map"]["ticket"] == sample.payloads["image"]["ticket"]
        assert bool(result.graphics) == (profile == "debug")

        compare.parameters["maximum_failed_fraction"] = 0.04
        graph.run()
        failing = compare.last_result
        assert compare.state == "fail", compare.error
        assert failing.fail_reasons[0]["code"] == "color_difference_area_above_limit"
        np.testing.assert_array_equal(failing.outputs["over_limit_mask"], mask)
    finally:
        graph.close()


@pytest.mark.parametrize("method", ["cie76", "ciede2000"])
def test_wired_lab_swatch_broadcasts_in_multiple_batches(method, monkeypatch):
    monkeypatch.setattr(skimage_delta_e, "_BATCH_SIZE", 3)
    reference = np.array([50, 2.6772, -79.7751])
    comparison = np.array([50, 0, -82.7485])
    sample = np.broadcast_to(comparison, (3, 5, 3)).copy()
    sample[0, 4] = reference
    sample[2, 1] = [65, 3, -60]
    weights = (1.5, 0.9, 1.2)
    block = _block(
        metric=method, lightness_weight=weights[0], chroma_weight=weights[1], hue_weight=weights[2]
    )
    result = block.execute(
        {"image": ImageArray(sample, "lab"), "reference_lab": reference.tolist()}
    )
    assert result and result.passed, block.error

    def expected(value):
        if method == "cie76":
            return np.linalg.norm(value - reference)
        return delta_e_2000(reference, value, weights)

    np.testing.assert_allclose(
        result.outputs["map"],
        [[expected(pixel) for pixel in row] for row in sample],
        atol=1e-9,
    )
    assert result.outputs["statistics"]["reference_kind"] == "lab_swatch"


@pytest.mark.parametrize(
    ("preset", "coefficients"),
    [
        ("graphic_arts", (1, 0.045, 0.015)),
        ("textiles", (2, 0.048, 0.014)),
        ("custom", (3, 0.03, 0.01)),
    ],
)
def test_cie94_uses_reference_first_and_applies_factors(preset, coefficients):
    reference = np.array([32, 25, 10], dtype=np.float64)
    sample = np.array([56, 60, -10], dtype=np.float64)
    block = _block(
        metric="ciede94",
        ciede94_preset=preset,
        lightness_weight=3,
        chroma_weight=1.2,
        hue_weight=0.85,
        ciede94_k1=0.03,
        ciede94_k2=0.01,
    )
    inputs = {
        "image": ImageArray(np.tile(sample, (2, 4, 1)), "lab"),
        "reference": ImageArray(np.tile(reference, (2, 4, 1)), "lab"),
    }
    result = block.execute(inputs)
    assert result and result.passed, block.error
    kl, k1, k2 = coefficients
    kwargs = {"kL": kl, "k1": k1, "k2": k2, "kC": 1.2, "kH": 0.85}
    forward = color.deltaE_ciede94(reference, sample, **kwargs)
    reversed_distance = color.deltaE_ciede94(sample, reference, **kwargs)
    assert forward != pytest.approx(reversed_distance)
    np.testing.assert_allclose(result.outputs["map"], forward)
    assert result.outputs["statistics"]["weights"] == kwargs


def test_relative_frame_checks_and_mask_region_intersection():
    sample = np.tile([50.0, 2.0, 0.0], (4, 5, 1))
    reference = np.tile([50.0, 0.0, 0.0], (4, 5, 1))
    spatial = frame([5, 4], "sample")
    sample_ticket = TicketClock().issue("part")
    image = ValuePacket(ImageArray(sample, "lab"), {"spatial": spatial, "ticket": sample_ticket})
    other = ValuePacket(ImageArray(reference, "lab"), {"spatial": frame([5, 4], "master")})
    block = _block(metric="cie76", maximum_delta_e=2)
    assert block.execute({"image": image, "reference": other}) is None
    assert "different coordinate frame" in block.error
    block.parameters["alignment"] = "pixel_grid"
    mask = np.zeros((4, 5), np.uint8)
    mask[:, 1:3] = 255
    region = {
        "model": "image_region_v1",
        "image_size": [5, 4],
        "shape": "rectangle",
        "rectangle": [2, 1, 3, 2],
        "coordinate_context": spatial,
    }
    result = block.execute({"image": image, "reference": other, "mask": mask, "region": region})
    assert result and result.passed, block.error
    expected = np.zeros((4, 5))
    expected[1:3, 2] = 2
    np.testing.assert_array_equal(result.outputs["map"], expected)
    assert result.outputs["statistics"]["mean"] == 2
    assert result.outputs["statistics"]["selected_pixels"] == 2
    assert not result.outputs["over_limit_mask"].any()
    assert result.payloads["map"]["ticket"] == sample_ticket


def test_rejects_conflicting_references_bad_shape_and_empty_selection():
    block = _block()
    image = np.zeros((4, 5, 3), np.uint8)
    assert block.execute({"image": image, "reference": image, "reference_lab": [0, 0, 0]}) is None
    assert "Wire one reference" in block.error
    assert block.execute({"image": image, "reference": image[:3]}) is None
    assert "identical width and height" in block.error
    assert block.execute({"image": image, "mask": np.zeros((4, 5), np.uint8)}) is None
    assert "at least one selected pixel" in block.error
