"""Qualify native 3D rank operations, anchors, masks and wide accumulators."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import skimage_volume_rank
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, geometry

sitk = pytest.importorskip("SimpleITK")
rank = pytest.importorskip("skimage.filters.rank")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/volume_rank_filter/volume_rank_filter.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.rank_volume", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_example_removes_the_impulse_and_counts_masked_neighbors(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        native = source.outputs["image"].image
        assert sitk.GetArrayViewFromImage(native)[6, 10, 14] == 850
        for name, center, corner, dtype in (
            ("median", 310, 310, np.uint16),
            ("pop", 7, 4, np.float64),
        ):
            result = graph.blocks[name].last_result
            image = result.outputs["image"].image
            values = sitk.GetArrayFromImage(image)
            assert values.dtype == dtype
            assert values[6, 10, 14] == center and values[3, 5, 8] == corner
            assert values[2, 5, 8] == 0
            assert geometry(image) == geometry(native)
            assert image.GetMetaData("fixture") == native.GetMetaData("fixture")
            assert result.payloads["image"]["ticket"] == source.payloads["image"]["ticket"]
            assert result.outputs["info"]["active_footprint_cells"] == 7
    finally:
        graph.close()


@pytest.mark.parametrize("operation", _block().parameter_choices["operation"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_exposed_operations_match_native_3d_rank_on_both_depths(operation, dtype):
    z, y, x = np.mgrid[:3, :4, :6]
    values = ((7 * x * x + 5 * y + 15 * z) % 200).astype(dtype)
    if dtype == np.uint16:
        values *= 5
    selected = (x + y + z) % 4 != 0
    block = _block(operation=operation, footprint="box", radius_xyz=[2, 1, 1])
    result = block.execute(
        {
            "image": MedicalImage(sitk.GetImageFromArray(values)),
            "mask": MedicalImage(sitk.GetImageFromArray(selected.astype(np.uint8))),
        }
    )
    assert result and result.passed, block.error
    output = sitk.GetArrayFromImage(result.outputs["image"].image)
    reference_storage = (
        np.empty(values.shape, dtype=np.float64) if operation in ("sum", "pop", "entropy") else None
    )
    expected = getattr(rank, operation)(
        values, np.ones((3, 3, 5), np.uint8), mask=selected, out=reference_storage
    )
    np.testing.assert_array_equal(output, expected)
    assert output.dtype == expected.dtype


def test_even_custom_footprint_and_shift_use_xyz_source_indices():
    z, y, x = np.mgrid[:5, :6, :7]
    values = (100 * z + 10 * y + x).astype(np.uint16)
    custom = np.zeros((2, 3, 5), np.uint8)
    custom[0, 1, 1] = 1
    block = _block(
        operation="maximum",
        footprint="custom",
        custom_footprint=custom.tolist(),
        shift_xyz=[-1, 1, 0],
    )
    result = block.execute({"image": MedicalImage(sitk.GetImageFromArray(values))})
    assert result and result.passed, block.error
    actual = sitk.GetArrayFromImage(result.outputs["image"].image)
    expected = np.zeros_like(values)
    expected[1:, 1:, :] = values[:-1, :-1, :]
    np.testing.assert_array_equal(actual, expected)
    info = result.outputs["info"]
    assert info["footprint_size_xyz"] == [5, 3, 2]
    assert info["anchor_xyz"] == [1, 2, 1]
    assert info["shift_xyz"] == [-1, 1, 0]


@pytest.mark.parametrize("dtype,level", [(np.uint8, 200), (np.uint16, 60000)])
def test_population_and_sum_widen_before_native_accumulation(dtype, level):
    values = np.full((7, 7, 7), level, dtype=dtype)
    wrapped = MedicalImage(sitk.GetImageFromArray(values))
    block = _block(operation="sum", footprint="box", radius=3)
    for operation, expected in (("sum", level * values.size), ("pop", values.size)):
        block.parameters["operation"] = operation
        if dtype == np.uint16:
            with pytest.warns(UserWarning, match="Bad rank filter performance"):
                result = block.execute({"image": wrapped})
        else:
            result = block.execute({"image": wrapped})
        assert result and result.passed, block.error
        actual = sitk.GetArrayFromImage(result.outputs["image"].image)
        assert actual.dtype == np.float64 and actual[3, 3, 3] == expected
        np.testing.assert_array_equal(sitk.GetArrayFromImage(wrapped.image), values)


def test_validation_rejects_bad_depth_mask_anchor_and_work(monkeypatch):
    values = np.full((3, 4, 5), 100, np.uint8)
    source = sitk.GetImageFromArray(values)
    source.SetSpacing((0.4, 0.8, 1.6))
    image = MedicalImage(source)
    block = _block()
    assert (
        block.execute({"image": MedicalImage(sitk.GetImageFromArray(values.astype(float)))}) is None
    )
    assert "uint8 or uint16" in block.error
    mask = MedicalImage(sitk.GetImageFromArray(np.ones_like(values)))
    assert block.execute({"image": image, "output_mask": mask}) is None
    assert "must share the physical grid" in block.error
    block.parameters["shift_xyz"] = [2, 0, 0]
    assert block.execute({"image": image}) is None
    assert "anchor inside the footprint" in block.error
    block.parameters.update(shift_xyz=[0, 0, 0], operation="noise_filter", radius=0)
    assert block.execute({"image": image}) is None
    assert "active neighbor" in block.error
    block.parameters["operation"] = "median"
    monkeypatch.setattr(skimage_volume_rank, "_MAX_HISTOGRAM_WORK", 1)
    assert block.execute({"image": image}) is None
    assert "rank work limit" in block.error
