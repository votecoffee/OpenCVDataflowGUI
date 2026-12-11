"""Verify native bilateral and median filters on calibrated medical grids."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")


@pytest.mark.parametrize("output_type", ["source", "float32"])
def test_bilateral_matches_native_and_limits_mask_to_writes(output_type):
    coords = np.indices((5, 7, 9))
    values = (4 * coords[0] + coords[1] + 2 * coords[2] + 40).astype(np.uint16)
    values[:, 2:5, 4] += 30
    source = sitk.GetImageFromArray(values)
    source.SetSpacing((0.6, 1.4, 2.4))
    source.SetOrigin((19.0, -14.0, 8.0))
    source.SetMetaData("fixture", "physical bilateral")
    selection = np.zeros_like(values, dtype=np.uint8)
    selection[:, 2:5, 3:6] = 1
    mask = sitk.GetImageFromArray(selection)
    mask.CopyInformation(source)

    work = source if output_type == "source" else sitk.Cast(source, sitk.sitkFloat32)
    expected = sitk.GetArrayFromImage(sitk.Bilateral(work, 0.9, 10.0, 64))
    tool = builtin_registry().create(
        "sitk.bilateral",
        parameters={
            "domain_sigma": 0.9,
            "range_sigma": 10,
            "range_gaussian_samples": 64,
            "output_type": output_type,
        },
    )
    result = tool.execute({"image": MedicalImage(source), "output_mask": MedicalImage(mask)})
    assert tool.state == "pass", tool.error
    output = result.outputs["image"].image
    assert same_geometry(output, source, tolerance=0)
    assert output.GetMetaData("fixture") == "physical bilateral"
    assert output.GetPixelID() == work.GetPixelID()
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(output), np.where(selection, expected, values)
    )
    assert result.outputs["info"]["effective_voxel_radius_xyz"] == [4, 2, 1]
    assert result.outputs["info"]["filtered_voxels"] == 45


def test_median_physical_radius_keeps_large_labels_exact_and_skips_coarse_axis():
    high = 2**64 - 1
    values = np.full((3, 7, 9), high - 1, dtype=np.uint64)
    values[:, 3, 4] = 0
    values[0] = high
    source = sitk.GetImageFromArray(values)
    source.SetSpacing((0.6, 0.8, 2.5))
    tool = builtin_registry().create(
        "sitk.median", parameters={"radius_units": "physical", "radius_xyz": [1.2]}
    )
    result = tool.execute({"image": MedicalImage(source)})
    assert tool.state == "pass", tool.error
    output = result.outputs["image"].image
    expected = values.copy()
    expected[:, 3, 4] = [high, high - 1, high - 1]
    assert output.GetPixelID() == sitk.sitkUInt64
    assert same_geometry(output, source, tolerance=0)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(output), expected)
    assert result.outputs["info"]["effective_voxel_radius_xyz"] == [2, 1, 0]


@pytest.mark.parametrize(
    "kind,parameters,reason",
    [
        ("sitk.median", {"radius_xyz": [1.5]}, "whole numbers"),
        ("sitk.median", {"radius_xyz": [1], "radius_units": "physical"}, "Effective radii"),
        ("sitk.bilateral", {"domain_sigma": 1}, "Bilateral kernel"),
    ],
)
def test_oversized_or_invalid_neighborhood_rejected_before_native_work(kind, parameters, reason):
    source = sitk.Image(10, 10, sitk.sitkUInt8)
    source.SetSpacing((0.01, 0.01))
    tool = builtin_registry().create(kind, parameters=parameters)
    assert tool.execute({"image": MedicalImage(source)}) is None
    assert reason in tool.error
    assert not tool.current_emissions


def test_saved_mri_compares_bilateral_and_median_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "neighborhood-smoothing.json"
    original = Graph.load(root / "bilateral_median/hippocampus_001.json", registry)
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        bilateral, median = (graph.blocks[n].last_result.outputs for n in ("bilateral", "median"))
        assert bilateral["info"]["effective_voxel_radius_xyz"] == [3, 3, 3]
        assert median["info"]["effective_voxel_radius_xyz"] == [1, 1, 1]
        assert bilateral["image"].image.GetPixelID() == sitk.sitkFloat32
        assert median["image"].image.GetPixelID() == sitk.sitkUInt8
        arrays = []
        for name in ("original_view", "bilateral_view", "median_view"):
            result = graph.blocks[name].last_result.outputs
            assert result["plane"]["center_xyz"] == [-18, -26, 15]
            arrays.append(np.asarray(result["image"]))
        assert all(array.shape == (51, 35) for array in arrays)
        assert len({array.tobytes() for array in arrays}) == 3
    finally:
        graph.close()
