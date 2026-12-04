"""Check masked pair counts and directional co-occurrence properties."""

import json
from math import radians
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/cooccurrence_angles/cooccurrence_angles.json"
)


@pytest.mark.parametrize("symmetric", [False, True])
def test_glcm_counts_both_selected_endpoints_and_uses_signed_offsets(symmetric):
    feature = pytest.importorskip("skimage.feature")
    image = np.array(
        [
            [10, 20, 30, 40],
            [20, 40, 30, 10],
            [30, 20, 10, 30],
            [40, 10, 40, 20],
        ],
        np.uint16,
    )
    levels = ((image.astype(int) - 10) * 4 // 30).clip(0, 3)
    mask = np.ones(image.shape, np.uint8)
    mask[1, 2] = 0
    region = {
        "model": "image_region_v1",
        "image_size": [4, 4],
        "shape": "rectangle",
        "rectangle": [1, 0, 3, 4],
    }
    valid = mask.astype(bool)
    valid[:, 0] = False
    offsets = [[1, 0], [-1, 1]]
    spatial = frame([4, 4], "surface")
    ticket = TicketClock().issue("camera")
    block = builtin_registry().create(
        "inspect.gray_level_cooccurrence",
        parameters={
            "levels": 4,
            "range_mode": "manual",
            "range_min": 10,
            "range_max": 40,
            "symmetric": symmetric,
            "offsets": offsets,
            "offset_index": 1,
            "metric": "entropy",
        },
    )
    result = block.execute(
        {
            "image": ValuePacket(image, {"ticket": ticket, "spatial": spatial}),
            "mask": mask,
            "region": region,
        }
    )
    assert result is not None, block.error
    measurements = result.outputs["measurements"]
    json.dumps(measurements, allow_nan=False)
    assert measurements["range"] == [10, 40]
    for row, (dx, dy) in zip(measurements["offsets"], offsets, strict=True):
        counts = np.zeros((4, 4), np.int32)
        for y, x in np.argwhere(valid):
            if 0 <= x + dx < 4 and 0 <= y + dy < 4 and valid[y + dy, x + dx]:
                counts[levels[y, x], levels[y + dy, x + dx]] += 1
        assert row["offset"] == [dx, dy]
        assert row["pair_count"] == counts.sum()
        if symmetric:
            counts += counts.T.copy()
        assert row["contrast"] == pytest.approx(feature.graycoprops(counts[..., None, None])[0, 0])
    assert result.outputs["value"] == pytest.approx(row["entropy"])
    np.testing.assert_allclose(result.outputs["matrix"], counts / counts.sum(), atol=1e-7)
    assert result.outputs["matrix"].dtype == np.float32
    assert result.payloads["matrix"]["ticket"] == ticket
    assert "spatial" not in result.payloads["matrix"]
    assert "Co-occurrence matrix" in result.graphics


def test_glcm_matches_unmasked_native_and_checks_inclusive_limit():
    feature = pytest.importorskip("skimage.feature")
    image = np.tile(np.array([0, 80, 160, 255], dtype=np.uint8), (6, 1))
    native = feature.graycomatrix(image, [1], [0, np.pi / 2], levels=256, symmetric=True)
    expected = feature.graycoprops(native, "contrast")[0]
    block = builtin_registry().create(
        "inspect.gray_level_cooccurrence",
        parameters={
            "levels": 256,
            "check_threshold": True,
            "threshold": float(expected[0]),
        },
    )
    result = block.execute({"image": image})
    assert result is not None and result.passed, block.error
    np.testing.assert_allclose(
        [r["contrast"] for r in result.outputs["measurements"]["offsets"]], expected
    )
    block.parameters["threshold"] = float(expected[0]) - 1
    result = block.execute({"image": image})
    assert result is not None and not result.passed, block.error
    assert result.fail_reasons[0]["code"] == "texture_cooccurrence_out_of_tolerance"


def test_glcm_rejects_no_selected_pairs_and_invalid_offsets():
    image = np.zeros((8, 9), np.uint8)
    mask = image.copy()
    mask[2, 3] = 255
    block = builtin_registry().create("inspect.gray_level_cooccurrence")
    assert block.execute({"image": image, "mask": mask}) is None
    assert "no selected pixel pairs" in block.error
    block.parameters["offsets"] = [[1, 0], [1, 0]]
    assert block.execute({"image": image}) is None
    assert "distinct" in block.error


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_distance_and_angle_match_native_matrix_and_properties(symmetric, masked):
    feature = pytest.importorskip("skimage.feature")
    pixels = np.random.default_rng(51).integers(0, 256, (16, 19), dtype=np.uint8)
    levels = 4
    quantized = ((pixels.astype(int) * levels // 255).clip(0, levels - 1)).astype(np.uint8)
    distances, angles = [1, 2.5], [0, 90, -45, 180]
    native = feature.graycomatrix(
        quantized,
        distances,
        [radians(value) for value in angles],
        levels=levels,
        symmetric=symmetric,
    )
    expected_offsets = [[1, 0], [0, 1], [1, -1], [-1, 0], [3, 0], [0, 3], [2, -2], [-3, 0]]
    tool = builtin_registry().create(
        "inspect.gray_level_cooccurrence",
        parameters={
            "sampling": "distance_angle",
            "distances": distances,
            "angles_degrees": angles,
            "levels": levels,
            "symmetric": symmetric,
            "matrix_mode": "counts",
        },
    )
    inputs = {"image": pixels}
    if masked:
        # The full mask exercises the manual pair path, including signed half-pixel rounding.
        inputs["mask"] = np.full_like(pixels, 255)
    for index, offset in enumerate(expected_offsets):
        tool.parameters["offset_index"] = index
        result = tool.execute(inputs)
        assert result is not None, tool.error
        by_distance, by_angle = divmod(index, len(angles))
        expected = native[..., by_distance, by_angle]
        rows = result.outputs["measurements"]["offsets"]
        assert rows[index]["offset"] == offset
        assert rows[index]["distance"] == distances[by_distance]
        assert rows[index]["angle_degrees"] == angles[by_angle]
        assert rows[index]["pair_count"] == expected.sum() // (2 if symmetric else 1)
        np.testing.assert_array_equal(result.outputs["matrix"], expected)
        assert result.outputs["matrix"].dtype == np.int32
        for key, name in (
            ("contrast", "contrast"),
            ("correlation", "correlation"),
            ("asm", "ASM"),
            ("entropy", "entropy"),
            ("variance", "variance"),
        ):
            value = feature.graycoprops(expected[..., None, None], name)[0, 0]
            assert rows[index][key] == pytest.approx(value)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"distances": [True]}, "numbers"),
        ({"angles_degrees": [30, 30]}, "distinct"),
        ({"distances": [1, 2, 3, 4, 5], "angles_degrees": [0, 45, 90, 135]}, "combinations"),
        ({"distances": [8], "angles_degrees": [0]}, "exceeds the image dimensions"),
        ({"distances": [1], "angles_degrees": [90], "offset_index": 1}, "existing offset"),
    ],
)
def test_distance_and_angle_validation(parameters, message):
    tool = builtin_registry().create(
        "inspect.gray_level_cooccurrence", parameters={"sampling": "distance_angle", **parameters}
    )
    assert tool.execute({"image": np.ones((8, 8), dtype=np.uint8)}) is None
    assert message in tool.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_stripe_example(profile):
    pytest.importorskip("skimage.feature")
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        for block_id, pair_counts in (
            ("full", [9504, 9500, 9408, 9400]),
            ("selected", [2256, 2256, 2208, 2208]),
        ):
            result = graph.blocks[block_id].last_result
            rows = result.outputs["measurements"]["offsets"]
            assert [row["offset"] for row in rows] == [[1, 0], [0, 1], [2, 0], [0, 2]]
            assert [row["contrast"] for row in rows] == [49, 0, 0, 0]
            assert [row["pair_count"] for row in rows] == pair_counts
        assert graph.blocks["full"].last_result.outputs["matrix"].sum() == 1.0
        assert graph.blocks["selected"].last_result.outputs["matrix"].sum() == 4512
    finally:
        graph.close()


def test_saved_offset_project_keeps_legacy_defaults():
    pytest.importorskip("skimage.feature")
    project = json.loads(PROJECT.read_text(encoding="utf-8"))
    for item in project["blocks"]:
        if item["type"] == "inspect.gray_level_cooccurrence":
            for key in ("sampling", "distances", "angles_degrees", "matrix_mode"):
                item["parameters"].pop(key)
    graph = Graph.from_dict(project, builtin_registry(), project_dir=PROJECT.parent)
    try:
        graph.run()
        legacy = graph.blocks["full"]
        assert legacy.state == "pass", legacy.error
        result = legacy.last_result.outputs
        assert result["matrix"].dtype == np.float32
        assert result["matrix"].sum() == 1
        rows = result["measurements"]["offsets"]
        assert len(rows) == 2
        assert [row["offset"] for row in rows] == [[1, 0], [0, 1]]
        assert [row["contrast"] for row in rows] == [49, 0]
        assert all("angle_degrees" not in row for row in rows)
    finally:
        graph.close()
