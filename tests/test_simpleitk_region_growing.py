"""Verify seed framing, threshold semantics and native region-growing modes."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")


def region(**parameters):
    return builtin_registry().create("sitk.region_grow", parameters=parameters)


def test_threshold_uses_fractional_bounds_and_frame_checked_physical_seed():
    values = np.zeros((7, 7, 7), np.uint16)
    values[1:4, 2:4, 3:5] = 10
    values[1, 1, 3] = 9
    values[1, 2, 5] = 12
    values[5, 5, 5] = 11
    expected = np.zeros(values.shape, np.uint8)
    expected[1:4, 2:4, 3:5] = 7
    native = sitk.GetImageFromArray(values)
    native.SetSpacing((0.7, 1.5, 3.0))
    native.SetOrigin((2, 3, 4))
    native.SetDirection((0.0, -1.0, 0, 1, 0, 0, 0, 0, 1))
    native.SetMetaData("kind", "synthetic calibrated fixture")
    source = MedicalImage(native)
    mapper = builtin_registry().create("sitk.index_to_physical", parameters={"rows": [[3, 2, 1]]})
    seed = mapper.execute({"image": source}).outputs["coordinates"]
    operator = region(lower=9.1, upper=11.1, replace_value=7)
    result = operator.execute({"image": source, "seeds": seed})
    assert operator.state == "pass", operator.error
    out = result.outputs["image"].image
    assert same_geometry(out, native) and out.GetPixelID() == sitk.sitkUInt8
    assert out.GetMetaData("kind") == "synthetic calibrated fixture"
    assert result.outputs["count"] == 12
    assert result.outputs["info"]["seed_indices_xyz"] == [[3, 2, 1]]
    np.testing.assert_array_equal(sitk.GetArrayFromImage(out), expected)

    seed["frame_id"] = "different"
    assert operator.execute({"image": source, "seeds": seed}) is None
    assert "different physical frames" in operator.error


@pytest.mark.parametrize("connectivity,count", [("face", 1), ("full", 2)])
def test_threshold_connectivity_and_nearest_seed_rounding(connectivity, count):
    array = np.zeros((4, 4, 4), np.uint8)
    array[1, 1, 2] = array[2, 2, 3] = 10
    operator = region(
        lower=10, upper=10, connectivity=connectivity, seeds_xyz=[[1.5, 1, 1], [2, 1, 1]]
    )
    result = operator.execute({"image": MedicalImage(sitk.GetImageFromArray(array))})
    assert result.outputs["count"] == count
    assert result.outputs["info"]["seed_indices_xyz"] == [[2, 1, 1]]


def test_neighborhood_and_confidence_controls_and_output_mask():
    values = np.full((7, 7, 7), 100, np.uint8)
    values[2:5, 2:5, 2:5] = 30
    source = MedicalImage(sitk.GetImageFromArray(values))
    seeds = [[3, 3, 3]]
    neighbor = region(method="neighborhood_connected", lower=30, upper=30, radius_xyz=[1])
    result = neighbor.execute({"image": source, "seeds": seeds})
    assert neighbor.state == "pass", neighbor.error
    assert result.outputs["count"] == 1
    assert result.outputs["info"]["radius_xyz"] == [1, 1, 1]
    assert sitk.GetArrayFromImage(result.outputs["image"].image)[3, 3, 3] == 1

    fit = region(method="confidence_connected", iterations=2, multiplier=1.5)
    result = fit.execute({"image": source, "seeds": seeds})
    assert fit.state == "pass", fit.error
    assert result.outputs["count"] == 27
    assert result.outputs["info"]["fit_mean"] == 30.0
    assert result.outputs["info"]["fit_variance"] == 0.0
    mask = np.zeros(values.shape, np.uint8)
    mask[2, 2, 2] = 1
    clipped = fit.execute(
        {"image": source, "seeds": seeds, "output_mask": MedicalImage(sitk.GetImageFromArray(mask))}
    )
    assert clipped.outputs["count"] == 1
    np.testing.assert_array_equal(sitk.GetArrayFromImage(clipped.outputs["image"].image), mask)


@pytest.mark.parametrize(
    "seeds,diagnostic", [([], "at least one seed"), ([[0, 0, 6]], "outside the medical image")]
)
def test_invalid_seeds_do_not_emit(seeds, diagnostic):
    operator = region()
    source = MedicalImage(sitk.Image(5, 5, 5, sitk.sitkUInt8))
    assert operator.execute({"image": source, "seeds": seeds}) is None
    assert diagnostic in operator.error
    assert not operator.current_emissions


def test_saved_mri_compares_three_methods_using_one_physical_point(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    project = Graph.load(root / "seeded_region_growing/hippocampus_001.json", registry)
    copy = tmp_path / "mri-seeds.json"
    try:
        project.save(copy)
    finally:
        project.close()
    graph = Graph.load(copy, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        for name, count in (("threshold", 221), ("neighborhood", 49), ("confidence", 1545)):
            result = graph.blocks[name].last_result
            assert result.outputs["count"] == count
            assert result.outputs["info"]["seed_indices_xyz"] == [[18, 37, 11]]
            assert result.payloads["image"]["ticket"]["value"] == "hippocampus_001"
        review = graph.blocks["review"].last_result
        assert review.outputs["plane"]["center_xyz"] == [-19, -38, 12]
        assert review.outputs["mask"][48, 48] == 255
        metrics = graph.blocks["overlap"].last_result.outputs["metrics"]
        assert metrics["predicted_voxels"] == 221 and metrics["reference_voxels"] == 1324
    finally:
        graph.close()
