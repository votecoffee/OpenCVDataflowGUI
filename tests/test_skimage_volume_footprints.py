"""Check native volume footprints, decomposition, and consistent XYZ anchors."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, geometry

sitk = pytest.importorskip("SimpleITK")
morphology = pytest.importorskip("skimage.morphology")
rank = pytest.importorskip("skimage.filters.rank")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/volume_footprints/volume_footprints.json"
)


def _volume(values):
    return {"image": MedicalImage(sitk.GetImageFromArray(values))}


def _morph(**parameters):
    return builtin_registry().create("skimage.morphology_volume", parameters=parameters)


def test_saved_footprints_spread_one_voxel_and_share_source_coordinates():
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        original = source.outputs["image"].image
        for name, count, decomposition in (
            ("strict_ball", 123, "none"),
            ("ball_sequence", 171, "sequence"),
            ("octahedron", 25, None),
            ("cuboid", 105, "separable"),
        ):
            result = graph.blocks[name].last_result
            output = result.outputs["image"].image
            values = sitk.GetArrayFromImage(output)
            assert (
                np.count_nonzero(values)
                == result.outputs["info"]["active_footprint_cells"]
                == count
            )
            assert result.outputs["info"].get("decomposition") == decomposition
            assert geometry(output) == geometry(original)
            assert output.GetMetaData("fixture") == "synthetic center impulse"
            assert result.payloads["image"]["ticket"] == source.payloads["image"]["ticket"]
            preview = graph.blocks[f"slice_{name}"].last_result.outputs["image"]
            np.testing.assert_array_equal(preview, values[6])
    finally:
        graph.close()


def test_rank_uses_the_full_relaxed_ball_neighborhood():
    values = np.random.default_rng(11).integers(0, 255, (7, 8, 9), dtype=np.uint8)
    block = builtin_registry().create(
        "skimage.rank_volume",
        parameters={
            "footprint": "ball",
            "radius": 3,
            "strict_radius": False,
            "operation": "median",
        },
    )
    result = block.execute(_volume(values))
    assert result and result.passed, block.error
    footprint = morphology.ball(3, strict_radius=False)
    expected = rank.median(values, footprint)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), expected)
    assert result.outputs["info"]["active_footprint_cells"] == 179


@pytest.mark.parametrize("operation", ["erosion", "dilation", "opening", "closing"])
def test_even_cuboid_sequence_falls_back_to_separable_and_keeps_floor_anchor(operation):
    values = np.random.default_rng(8).integers(-100, 100, (7, 8, 9), dtype=np.int16)
    block = _morph(operation=operation, footprint="cuboid", size_xyz=[4, 3, 2], mode="mirror")
    native = _volume(values)
    flat = block.execute(native)
    assert flat and flat.passed, block.error
    block.parameters["decomposition"] = "sequence"
    separated = block.execute(native)
    assert separated and separated.passed, block.error
    reference_footprint = np.pad(
        morphology.footprint_rectangle((2, 3, 4)), ((0, 1), (0, 0), (0, 1))
    )
    expected = getattr(morphology, operation)(values, reference_footprint, mode="mirror")
    assert separated.outputs["info"]["decomposition"] == "separable"
    assert separated.outputs["info"]["anchor_xyz"] == [2, 1, 1]
    for result in (flat, separated):
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(result.outputs["image"].image), expected
        )


@pytest.mark.parametrize(
    "preset, controls, cells",
    [
        ("ball", {"radius": 0}, 1),
        ("octahedron", {"radius": 0}, 1),
        ("cuboid", {"size_xyz": [5, 3, 1]}, 15),
    ],
)
def test_sequence_omits_zero_passes(preset, controls, cells):
    values = np.zeros((5, 7, 9), np.uint8)
    values[2, 3, 4] = 200
    block = _morph(footprint=preset, operation="dilation", decomposition="sequence", **controls)
    result = block.execute(_volume(values))
    assert result and result.passed, block.error
    assert np.count_nonzero(sitk.GetArrayFromImage(result.outputs["image"].image)) == cells


@pytest.mark.parametrize(
    "config, error",
    [
        ({"footprint": "ball", "radius_xyz": [1, 2, 3]}, "equal XYZ radii"),
        ({"footprint": "cuboid", "size_xyz": [5, 0, 1]}, "between 1 and 31"),
        ({"footprint": "ball", "decomposition": "separable"}, "Use sequence for a ball"),
        (
            {"footprint": "octahedron", "radius_xyz": [1, 2, 3], "decomposition": "sequence"},
            "equal-radius octahedron",
        ),
        (
            {"footprint": "box", "decomposition": "sequence", "shift_xyz": [1, 0, 0]},
            "zero anchor shift",
        ),
    ],
)
def test_rejects_invalid_shape_and_decomposition_combinations(config, error):
    block = _morph(**config)
    assert block.execute(_volume(np.ones((3, 4, 5), np.uint8))) is None
    assert error in block.error
