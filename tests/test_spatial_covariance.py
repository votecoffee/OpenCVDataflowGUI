"""Patch footprint selection, double-precision covariance, and texture qualification."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import spatial_covariance
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/custom tools/spatial_texture_covariance"
TYPE = "cv.spatial_texture_covariance"


@pytest.fixture(scope="module")
def registry():
    return builtin_registry()


@pytest.mark.parametrize("statistic", spatial_covariance.STATISTICS)
def test_matches_direct_complex_patch_products_with_stride_and_mask(
    registry, monkeypatch, statistic
):
    monkeypatch.setattr(spatial_covariance, "BATCH_VALUES", 18)
    rng = np.random.default_rng(90)
    re, im = (rng.normal(size=(7, 10)) for _ in range(2))
    mask = np.full(re.shape, 255, np.uint8)
    mask[2, 3] = mask[5, 8] = 0
    block = registry.create(
        TYPE,
        parameters={
            "window_rows": 2,
            "window_cols": 3,
            "stride_x": 2,
            "stride_y": 2,
            "statistic": statistic,
        },
    )
    result = block.execute({"image": re, "imaginary": im, "mask": mask})
    assert result and result.passed, block.error
    signal = re + 1j * im
    patches = []
    for y in range(0, 6, 2):
        for x in range(0, 8, 2):
            if mask[y : y + 2, x : x + 3].all():
                patches.append(signal[y : y + 2, x : x + 3].flatten(order="F"))
    assert len(patches) > 3
    vectors = np.stack(patches)
    mean = vectors.mean(axis=0)
    if statistic == "second_moment":
        expected = sum(np.outer(v, v.conj()) for v in vectors) / len(vectors)
    else:
        expected = np.cov(vectors, rowvar=False, bias=statistic == "population_covariance")
    real = result.outputs["covariance"]
    imag = result.outputs["imaginary_covariance"]
    assert real.dtype == imag.dtype == np.float64
    cov = real + 1j * imag
    np.testing.assert_allclose(cov, expected, atol=1e-14)
    np.testing.assert_array_equal(cov, cov.T.conj())
    report = result.outputs["report"]
    assert report["window_size"] == [3, 2] and report["stride"] == [2, 2]
    assert report["candidate_count"] == 12 and report["sample_count"] == len(patches)
    np.testing.assert_allclose(report["mean_real"], mean.real, atol=1e-14)
    np.testing.assert_allclose(report["mean_imaginary"], mean.imag, atol=1e-14)


def test_region_and_mask_use_complete_footprints_with_stable_large_offset(registry):
    h, w = 9, 12
    rng = np.random.default_rng(321)
    offsets = rng.integers(-15, 16, (h, w))
    source = 2.0**48 + offsets.astype(np.float64)
    geometry = frame([w, h], "texture-camera")
    ticket = TicketClock("patch").issue("camera", "fixed", "part-90")
    payload = {"spatial": geometry, "ticket": ticket}
    mask = np.full((h, w), 255, np.uint8)
    mask[3, 4] = 0
    region = {
        "model": "image_region_v1",
        "shape": "rectangle",
        "image_size": [w, h],
        "rectangle": [2, 1, 8, 6],
        "coordinate_context": geometry,
    }
    block = registry.create(TYPE, parameters={"window_rows": 2, "window_cols": 2})
    result = block.execute({"image": ValuePacket(source, payload), "mask": mask, "region": region})
    assert result and result.passed, block.error
    expected = np.stack(
        [
            offsets[y : y + 2, x : x + 2].flatten(order="F")
            for y in range(1, 6)
            for x in range(2, 9)
            if mask[y : y + 2, x : x + 2].all()
        ]
    )
    assert result.outputs["report"]["sample_count"] == len(expected) == 31
    np.testing.assert_allclose(
        result.outputs["covariance"],
        np.cov(expected, rowvar=False, bias=True),
        atol=1e-12,
    )
    assert result.outputs["imaginary_covariance"] is NO_VALUE
    packet = result.payloads["covariance"]
    assert packet["ticket"] == ticket and "spatial" not in packet
    assert packet["covariance_axes"]["feature_order"] == "column_major"
    assert result.payloads["report"]["spatial"] == geometry


def test_component_validation_and_single_patch_statistics(registry):
    raster = np.array([[1, 2], [3, 4]], np.uint16)
    settings = {"window_rows": 2, "window_cols": 2}
    block = registry.create(TYPE, parameters=settings)
    result = block.execute({"image": raster})
    assert result and not result.outputs["covariance"].any()
    assert result.outputs["report"]["mean_real"] == [1, 3, 2, 4]
    block.parameters["statistic"] = "sample_covariance"
    assert block.execute({"image": raster}) is None
    assert "at least two patches" in block.error
    block.parameters["statistic"] = "second_moment"
    grid = {"spatial": frame([2, 2], "real")}
    other = {"spatial": frame([2, 2], "imaginary")}
    assert (
        block.execute(
            {
                "image": ValuePacket(raster, grid),
                "imaginary": ValuePacket(raster, other),
            }
        )
        is None
    )
    assert "sample grids differ" in block.error
    clock = TicketClock()
    assert (
        block.execute(
            {
                "image": ValuePacket(raster, {**grid, "ticket": clock.issue("first")}),
                "imaginary": ValuePacket(raster, {**grid, "ticket": clock.issue("second")}),
            }
        )
        is None
    )
    assert "different tickets" in block.error


@pytest.mark.parametrize(
    ("settings", "shape", "message"),
    (
        ({"window_rows": 17, "window_cols": 16}, (20, 20), "256 pixels"),
        ({"window_cols": 9}, (8, 8), "fit the image"),
        ({"window_cols": 16, "window_rows": 16}, (220, 260), "work limit"),
    ),
)
def test_work_and_output_limits_precede_the_accumulator(
    registry, monkeypatch, settings, shape, message
):
    def unexpected(*args):
        pytest.fail("Invalid settings reached the covariance accumulator")

    monkeypatch.setattr(spatial_covariance, "estimate_covariance", unexpected)
    block = registry.create(TYPE, parameters=settings)
    assert block.execute({"image": np.zeros(shape, np.uint8)}) is None
    assert message in block.error


def test_empty_patch_support_and_overflow_report_diagnostics(registry):
    block = registry.create(TYPE, parameters={"window_rows": 2, "window_cols": 2})
    image = np.zeros((8, 8), np.float64)
    mask = np.eye(8, dtype=np.uint8) * 255
    assert block.execute({"image": image, "mask": mask}) is None
    assert "No complete patch" in block.error
    image[:, ::2] = 1e250
    assert block.execute({"image": image}) is None
    assert "finite double precision" in block.error


@pytest.mark.parametrize("profile", ("debug", "lean"))
def test_saved_texture_examples_judge_brightness_and_direction_changes(registry, profile):
    for name, expected, distance in (("normal", True, 0.0152131), ("defect", False, 1.3781794)):
        graph = Graph.load(EXAMPLE / f"{name}_texture.json", registry)
        try:
            graph.set_run_profile(profile)
            graph.set_branch_workers(3)
            graph.run()
            block = graph.blocks["sample_covariance"]
            assert block_entry(block).path == ("Custom", "Image processing", "Statistics")
            result = block.last_result
            assert result and result.passed, block.error
            assert result.outputs["report"]["sample_count"] == 1440
            assert result.outputs["covariance"].shape == (25, 25)
            assert bool(result.graphics) == (profile == "debug")
            judge = graph.blocks["compare"].last_result
            assert judge and judge.passed == expected
            assert judge.outputs["value"] == pytest.approx(distance, abs=1e-6)
        finally:
            graph.close()
