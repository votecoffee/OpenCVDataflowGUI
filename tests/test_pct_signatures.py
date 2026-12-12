"""Seeded native PCT, selected neighborhoods, and ticketed SQFD qualification."""

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame, metadata
from opencv_dataflow.pct_signatures import DISTRIBUTIONS, FEATURES, MODEL
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/opencv tools/pct_texture_signatures"
EXTRACT = "inspect.pct_signature"
COMPARE = "inspect.pct_sqfd"


@pytest.fixture(scope="module")
def registry():
    return builtin_registry()


def test_native_seeded_signature_with_weighting_and_source_payload(registry):
    image = cv2.imread(str(EXAMPLE / "assets/reference.png"))
    rgb = ImageArray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "rgb")
    shape = frame([144, 112], "camera")
    ticket = TicketClock().issue("source")
    opts = {
        "seed": 283,
        "sample_count": 240,
        "initial_seeds": 16,
        "max_clusters": 12,
        "window_radius": 2,
        "grayscale_bits": 5,
        "iterations": 6,
        "joining_distance": 0.03,
        "drop_threshold": 0.5,
        "cluster_min_size": 1,
        "cluster_distance": "l1",
        "feature_weights": [2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "feature_offsets": [0.2, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
    block = registry.create(EXTRACT, parameters=opts)
    result = block.execute({"image": ValuePacket(rgb, {"spatial": shape, "ticket": ticket})})
    assert result and result.passed, block.error
    record = result.outputs["signature"]
    native = cv2.xfeatures2d
    rng = np.random.default_rng(283)
    y, x = np.divmod(rng.choice(112 * 144, 240, replace=False), 144)
    points = np.column_stack(((x + 0.5) / 144, (y + 0.5) / 112)).astype(np.float32)
    fixture = native.PCTSignatures_create(points, rng.choice(240, 16, replace=False).tolist())
    fixture.setWindowRadius(2)
    fixture.setGrayscaleBits(5)
    fixture.setIterationCount(6)
    fixture.setMaxClustersCount(12)
    fixture.setClusterMinSize(1)
    fixture.setJoiningDistance(0.03)
    fixture.setDropThreshold(0.5)
    fixture.setDistanceFunction(native.PCTSignatures_L1)
    fixture.setWeights([1.0, *opts["feature_weights"]])
    fixture.setTranslations([0.0, *opts["feature_offsets"]])
    expected = fixture.computeSignature(image)
    np.testing.assert_array_equal(record["centroids"], expected)
    np.testing.assert_array_equal(result.outputs["image"], image[..., ::-1])
    assert metadata(result.outputs["image"])["spatial"] == shape
    assert result.payloads["signature"]["ticket"] == ticket
    assert result.outputs["count"] == len(expected)
    for row, circle in zip(expected, result.drawings["PCT centroids"].objects[1:], strict=True):
        np.testing.assert_allclose(
            np.mean(circle.points, axis=0),
            [(row[1] - 0.2) / 2 * 144, (row[2] + 0.2) / 3 * 112],
            atol=1e-5,
        )
    assert block_entry(block).path[:2] == ("OpenCV", "Extra 2D Features (xfeatures2d)")


@pytest.mark.parametrize("sampling", DISTRIBUTIONS)
def test_repeatable_masked_signature_ignores_unselected_pixels(registry, sampling):
    rng = np.random.default_rng(39)
    image = rng.integers(20, 220, (55, 77), dtype=np.uint8)
    mask = np.zeros_like(image)
    cv2.ellipse(mask, (38, 26), (28, 21), 0, 0, 360, 255, -1)
    cv2.circle(mask, (37, 26), 6, 0, -1)
    modified = np.where(mask, image, 255 - image)
    image.flags.writeable = False
    opts = {"sampling": sampling, "sample_count": 180, "initial_seeds": 12, "seed": 21}
    block = registry.create(EXTRACT, parameters=opts)
    first = block.execute({"image": image, "mask": mask})
    second = block.execute({"image": modified, "mask": mask})
    assert first and second and second.passed, block.error
    record = first.outputs["signature"]
    assert second.outputs["signature"] == record
    assert record["patch_xywh"] == [10, 5, 57, 43]
    assert record["sample_count"] == 180 < record["eligible_pixels"] < cv2.countNonZero(mask)
    other = registry.create(EXTRACT, parameters={**opts, "seed": 22})
    assert (
        other.execute({"image": image, "mask": mask}).outputs["signature"]["centroids"]
        != record["centroids"]
    )


def record(rows):
    return {
        "model": MODEL,
        "features": list(FEATURES),
        "centroids": rows,
        "settings": {
            "feature_weights": [1.0] * 7,
            "feature_offsets": [0.0] * 7,
            "window_radius": 3,
            "grayscale_bits": 4,
        },
    }


def test_sqfd_native_value_and_double_precision_near_identity(registry):
    block = registry.create(COMPARE)
    ref = record([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    sample = record([[1.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    inputs = {"reference": ref, "sample": sample}
    result = block.execute(inputs)
    assert result and result.passed, block.error
    assert result.outputs["report"]["method"] == "opencv"
    assert result.outputs["distance"] == pytest.approx(np.sqrt(0.4), abs=2e-7)
    near = deepcopy(sample)
    near["centroids"][0][1] = 1e-9
    result = block.execute({"reference": ref, "sample": near})
    assert result and result.outputs["report"]["method"] == "float64"
    assert result.outputs["distance"] == pytest.approx(np.sqrt(2e-9), rel=1e-6)
    assert block.execute({"reference": sample, "sample": sample}).outputs["distance"] == 0.0


def test_sqfd_weight_normalization_symmetry_and_incompatible_records(registry):
    ref = record([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    sample = record([[0.7, -0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]])
    block = registry.create(COMPARE, parameters={"distance_function": "chebyshev"})
    one = block.execute({"reference": ref, "sample": sample}).outputs["distance"]
    two = block.execute({"reference": sample, "sample": ref}).outputs["distance"]
    assert one == two == pytest.approx(np.sqrt(2 - 2 / 1.3))
    sample["settings"]["grayscale_bits"] = 6
    assert block.execute({"reference": ref, "sample": sample}) is None
    assert "same feature weights" in block.error
    sample["settings"]["grayscale_bits"] = 4
    sample["centroids"][0][0] = -0.01
    assert block.execute({"reference": ref, "sample": sample}) is None
    assert "Invalid PCT centroid weights or features" in block.error


@pytest.mark.parametrize(
    "settings, shape, expected",
    [
        ({"window_radius": 32, "grayscale_bits": 8, "sample_count": 4096}, (90, 90), "work limit"),
        ({"initial_seeds": 32}, (4, 4), "Too few complete neighborhoods"),
        ({"drop_threshold": 1.0}, (16, 16), "Drop threshold"),
        ({"drop_threshold": 0.99999999}, (16, 16), "Drop threshold"),
        ({"feature_weights": [0.0] * 7}, (16, 16), "Enable at least one"),
    ],
)
def test_invalid_extraction_stops_before_native_work(
    registry, monkeypatch, settings, shape, expected
):
    monkeypatch.setattr(
        cv2.xfeatures2d, "PCTSignatures_create", lambda *args: pytest.fail("PCT executed")
    )
    block = registry.create(EXTRACT, parameters=settings)
    assert block.execute({"image": np.zeros(shape, np.uint8)}) is None
    assert expected in block.error


@pytest.mark.parametrize("profile", ("debug", "lean"))
def test_saved_jobs_rank_normal_and_defect_and_keep_settings(registry, profile, tmp_path):
    measured = []
    for name, expected in (("normal", True), ("defect", False)):
        graph = Graph.load(EXAMPLE / f"{name}_texture.json", registry)
        output = tmp_path / f"{name}.json"
        try:
            graph.set_run_profile(profile)
            graph.set_branch_workers(3)
            original_settings = graph.blocks["sample_pct"].parameters.copy()
            graph.save(output)
            graph.run()
            sample = graph.blocks["sample_pct"].last_result
            assert sample and sample.passed
            assert sample.outputs["signature"]["sample_count"] == 640
            assert bool(sample.drawings) == (profile == "debug")
            judge = graph.blocks["judgment"].last_result
            assert judge and judge.final_judgment is expected
            result = graph.blocks["compare"].last_result
            assert result and result.passed is expected
            assert result.outputs["report"]["method"] == "opencv"
            if not expected:
                assert judge.fail_reasons[0]["code"] == "pct_distance_above_limit"
            measured.append(result.outputs["distance"])
        finally:
            graph.close()
        reopened = Graph.load(output, registry)
        try:
            assert reopened.blocks["sample_pct"].parameters == original_settings
        finally:
            reopened.close()
    assert measured == pytest.approx([0.2070232, 1.1282501], abs=2e-6)
