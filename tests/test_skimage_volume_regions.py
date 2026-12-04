"""Check physical 3D measurement units, orientation, and optional inputs."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("skimage.measure")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/volume_region_measurements/volume_region_measurements.json"
)


def _block(**parameters):
    return builtin_registry().create("skimage.region_properties_volume", parameters=parameters)


def test_saved_example_measures_known_cuboids_in_physical_xyz():
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        labeling = graph.blocks["labels"].last_result
        result = graph.blocks["measure"].last_result
        assert result.outputs["count"] == 2
        report = result.outputs["measurements"]
        assert report["length_unit"] == "mm" and report["voxel_volume"] == 1.5
        for row, ident, low, high, physical, mean in (
            (report["rows"][0], 1, (4, 3, 2), (9, 7, 5), (3.25, -3, 36), 120),
            (report["rows"][1], 2, (11, 8, 6), (14, 11, 10), (-3.5, 0, 45), 210),
        ):
            size = np.subtract(high, low)
            spacing = np.array((0.5, 1.5, 2.0))
            assert row["label"] == ident and row["voxel_count"] == np.prod(size)
            assert row["volume"] == row["voxel_count"] * 1.5
            assert row["bbox_min_xyz"] == list(low) and row["bbox_stop_xyz"] == list(high)
            np.testing.assert_allclose(row["bbox_size_physical_xyz"], size * spacing)
            np.testing.assert_allclose(row["centroid_index_xyz"], (np.add(low, high) - 1) / 2)
            np.testing.assert_allclose(row["centroid_physical_xyz"], physical)
            variance = (size**2 - 1) / 12 * spacing**2
            world_variance = variance[[1, 0, 2]]
            tensor = np.diag(world_variance.sum() - world_variance)
            np.testing.assert_allclose(row["inertia_tensor_physical_xyz"], tensor, atol=1e-12)
            np.testing.assert_allclose(
                row["inertia_eigenvalues"], sorted(tensor.diagonal(), reverse=True)
            )
            assert row["axis_major_length"] >= row["axis_minor_length"] > 0
            assert row["extent"] == 1
            assert row["intensity"] == {
                "minimum": mean,
                "maximum": mean,
                "mean": mean,
                "median": mean,
                "standard_deviation": 0.0,
            }
        output = result.outputs["labels"].image
        assert output.GetMetaData("fixture") == "synthetic cuboids on a rotated calibrated grid"
        assert result.payloads["labels"]["ticket"] == labeling.payloads["labels"]["ticket"]
    finally:
        graph.close()


def test_mask_preserves_sparse_source_ids_and_rotates_off_diagonal_inertia():
    ident = 2**32 - 1
    values = np.zeros((5, 6, 8), np.uint32)
    values[1, 1, 1] = values[3, 4, 5] = values[3, 4, 6] = ident
    values[0, 0, 0] = 7
    source = sitk.GetImageFromArray(values)
    source.SetOrigin((10.0, -6.0, 30.0))
    source.SetSpacing((0.5, 1.5, 2.0))
    cos, sin = 0.6, 0.8
    source.SetDirection((cos, -sin, 0, sin, cos, 0, 0, 0, 1))
    selected = np.ones_like(values, dtype=np.uint8)
    selected[3, 4, 6] = 0
    mask = sitk.GetImageFromArray(selected)
    mask.CopyInformation(source)
    block = _block(ignored_labels=[0, 7], cache=False)
    result = block.execute({"labels": MedicalImage(source), "mask": MedicalImage(mask)})
    assert result and result.passed, block.error
    assert result.outputs["count"] == 1
    (row,) = result.outputs["measurements"]["rows"]
    assert row["label"] == ident and row["voxel_count"] == 2
    assert row["bbox_min_xyz"] == [1, 1, 1] and row["bbox_stop_xyz"] == [6, 5, 4]
    points = np.array([source.TransformIndexToPhysicalPoint(i) for i in ((1, 1, 1), (5, 4, 3))])
    covariance = np.cov(points, rowvar=False, bias=True)
    np.testing.assert_allclose(row["centroid_physical_xyz"], points.mean(axis=0))
    np.testing.assert_allclose(
        row["inertia_tensor_physical_xyz"],
        np.trace(covariance) * np.eye(3) - covariance,
        atol=1e-12,
    )
    assert "intensity" not in row
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["labels"].image), values)


def test_intensity_grid_and_ticket_validation():
    values = np.ones((3, 3, 3), np.uint8)
    labels, intensity = (MedicalImage(sitk.GetImageFromArray(values)) for _ in range(2))
    clock = TicketClock()
    inputs = {
        "labels": ValuePacket(labels, {"ticket": clock.issue("test", "external", "labels")}),
        "intensity_image": ValuePacket(
            intensity, {"ticket": clock.issue("test", "external", "intensity")}
        ),
    }
    block = _block()
    assert block.execute(inputs) is None
    assert "different tickets" in block.error
    block.parameters["intensity_alignment"] = "physical_grid"
    result = block.execute(inputs)
    assert result and result.passed, block.error
    intensity.image.SetOrigin((1.0, 0.0, 0.0))
    assert block.execute(inputs) is None
    assert "same physical voxel grid" in block.error


def test_region_limit_and_empty_label_volume():
    values = np.arange(8, dtype=np.int16).reshape((2, 2, 2))
    source = MedicalImage(sitk.GetImageFromArray(values))
    block = _block(maximum_regions=1)
    assert block.execute({"labels": source}) is None
    assert "Too many measured regions" in block.error
    block.parameters["ignored_labels"] = list(range(8))
    result = block.execute({"labels": source})
    assert result and result.passed, block.error
    assert result.outputs["count"] == 0
    assert result.outputs["measurements"]["rows"] == []
