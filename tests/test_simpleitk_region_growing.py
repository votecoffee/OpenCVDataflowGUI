"""Verify seed framing, threshold semantics and native region-growing modes."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_coordinates import MEDICAL_COORDINATE_MODEL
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
    seed = {
        "model": MEDICAL_COORDINATE_MODEL,
        "space": "physical",
        "frame_id": "fixture",
        "points_xyz": [list(native.TransformIndexToPhysicalPoint((3, 2, 1)))],
    }
    operator = region(lower=9.1, upper=11.1, replace_value=7, frame_id="fixture")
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


def test_zero_confidence_radius_uses_distinct_seed_samples():
    values = np.pad(np.full((3, 3), 10, np.uint8), 2)
    source = MedicalImage(sitk.GetImageFromArray(values))
    operator = region(method="confidence_connected", initial_radius=0, iterations=0)
    assert operator.execute({"image": source, "seeds": [[2, 2], [2, 2]]}) is None
    assert "at least two distinct seed voxels" in operator.error
    assert not operator.current_emissions

    result = operator.execute({"image": source, "seeds": [[2, 2], [3, 2]]})
    assert operator.state == "pass", operator.error
    assert result.outputs["count"] == 9
    assert result.outputs["info"]["fit_mean"] == 10.0
    assert result.outputs["info"]["fit_variance"] == 0.0


def test_saved_region_growing_notebook_matches_native_masks_and_filmstrip(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    path = root / "region_growing_notebook/mri_region_growing.json"
    registry = builtin_registry()
    saved = tmp_path / path.name
    graph = Graph.load(path, registry)
    try:
        graph.save(saved)
    finally:
        graph.close()

    assets = root / "assets/msd_hippocampus"
    mri = sitk.ReadImage(str(assets / "images/hippocampus_001.nii.gz"))
    truth = (
        sitk.GetArrayFromImage(sitk.ReadImage(str(assets / "labels/hippocampus_001.nii.gz"))) == 1
    )
    image = sitk.Cast(mri, sitk.sitkFloat64)
    seed = mri.TransformPhysicalPointToIndex((-19.0, -38.0, 12.0))
    assert seed == (18, 37, 11)
    native_results = (
        ("threshold", sitk.ConnectedThreshold(image, [seed], lower=40, upper=44), 221, 208),
        (
            "neighborhood",
            sitk.NeighborhoodConnected(image, [seed], lower=35, upper=52, radius=[1, 1, 1]),
            49,
            49,
        ),
        ("confidence", sitk.ConfidenceConnected(image, [seed], 2, 1.5, 1), 1545, 329),
    )

    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        joined = graph.blocks["comparison"].last_result.outputs["image"]
        (row,) = graph.filmstrip.snapshot()
        assert row["state"] == "pass" and row["override"] is not None
        assert metadata(joined)["ticket"] == row["ticket"]
        assert joined.shape == (51, 111)
        baseline = sitk.GetArrayViewFromImage(mri)[11]
        for index, (name, expected, count, intersection) in enumerate(native_results):
            result = graph.blocks[name].last_result
            actual = result.outputs["image"].image
            assert same_geometry(actual, mri, tolerance=0)
            assert result.outputs["count"] == count
            assert result.outputs["info"]["seed_indices_xyz"] == [[18, 37, 11]]
            assert result.payloads["image"]["ticket"] == row["ticket"]
            mask = sitk.GetArrayViewFromImage(expected) != 0
            np.testing.assert_array_equal(sitk.GetArrayViewFromImage(actual), mask)
            assert int((mask & truth).sum()) == intersection
            metrics = graph.blocks[name + "_dice"].last_result.outputs["metrics"]
            assert metrics["reference_voxels"] == int(truth.sum()) == 1324
            assert metrics["dice"] == pytest.approx(2 * intersection / (count + truth.sum()))

            offset = index * 38
            panel = joined[:, offset : offset + 35]
            np.testing.assert_array_equal(panel[~mask[11]], baseline[~mask[11]])
            assert np.all(panel[mask[11]] > baseline[mask[11]])
    finally:
        graph.close()
