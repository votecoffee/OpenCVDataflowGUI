"""Test volumetric edge detection and fiducial measurements on the native grid."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")


def test_canny_keeps_rotated_grid_and_writes_only_inside_output_mask():
    y, x = np.indices((35, 37))
    values = (((x - 18) ** 2 + (y - 16) ** 2) < 70).astype(np.uint8) * 230
    source = sitk.GetImageFromArray(values)
    source.SetSpacing((0.8, 1.2))
    source.SetDirection((0.0, -1.0, 1.0, 0.0))
    source.SetOrigin((21.0, 43.0))
    source.SetMetaData("fixture", "rotated")
    selected = x < 18
    mask = sitk.GetImageFromArray(selected.astype(np.uint8))
    mask.CopyInformation(source)
    tool = builtin_registry().create(
        "sitk.canny",
        parameters={
            "variance_xyz": [1.0, 1.2],
            "lower": 3.0,
            "upper": 7.0,
            "precision": "float64",
        },
    )
    result = tool.execute({"image": MedicalImage(source), "mask": MedicalImage(mask)})
    assert tool.state == "pass", tool.error
    actual = result.outputs["image"].image
    assert same_geometry(actual, source, tolerance=0) and actual.GetMetaData("fixture") == "rotated"
    expected = sitk.CannyEdgeDetection(
        sitk.Cast(source, sitk.sitkFloat64), 3.0, 7.0, [1.0, 1.2], [0.01, 0.01]
    )
    valid = (sitk.GetArrayViewFromImage(expected) != 0) & selected
    assert 0 < result.outputs["count"] == int(valid.sum())
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(actual), valid)
    mask.SetOrigin((20.0, 43.0))
    assert tool.execute({"image": MedicalImage(source), "mask": MedicalImage(mask)}) is None
    assert "exact reference grid" in tool.error
    assert not tool.current_emissions


def test_sphere_fit_recovers_center_in_rotated_anisotropic_geometry_and_rejects_plane():
    image = sitk.Image(17, 15, 11, sitk.sitkUInt8)
    image.SetSpacing((0.5, 1.0, 2.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    image.SetOrigin((814.3, -1782.9, -91.7))
    seed = (8, 6, 4)
    xyz = image.TransformIndexToPhysicalPoint(seed)
    for index in [(4, 6, 4), (12, 6, 4), (8, 4, 4), (8, 8, 4), (8, 6, 3), (8, 6, 5)]:
        image[index] = 23
    tool = builtin_registry().create(
        "sitk.measure_sphere",
        parameters={
            "label": 23,
            "method": "edge_fit",
            "frame_id": "calibrated-fixture",
        },
    )
    result = tool.execute({"image": MedicalImage(image)})
    assert tool.state == "pass", tool.error
    assert result.outputs["radius"] == pytest.approx(2.0)
    assert result.outputs["info"]["rms_radial_residual"] == pytest.approx(0.0)
    center = result.outputs["center"]
    assert center["points_xyz"][0] == pytest.approx(xyz)
    assert center["frame_id"] == "calibrated-fixture"
    image[8, 6, 3] = image[8, 6, 5] = 0
    assert tool.execute({"image": MedicalImage(image)}) is None
    assert "non-coplanar" in tool.error
    assert not tool.current_emissions


def test_saved_cbct_comparison_matches_native_volume_and_independent_edge_fit(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/fiducial_notebook"
    path = root / "cbct_spherical_fiducial.json"
    saved = tmp_path / path.name
    registry = builtin_registry()
    graph = Graph.load(path, registry)
    try:
        graph.save(saved)
    finally:
        graph.close()

    cbct = sitk.ReadImage(str(root / "phantom2_fiducial.mha"))
    fill = sitk.OtsuThreshold(cbct, 0, 1, 100)
    edge = sitk.CannyEdgeDetection(sitk.Cast(cbct, sitk.sitkFloat32), 50, 200, [2.0] * 3)
    shape = sitk.LabelShapeStatisticsImageFilter()
    shape.Execute(fill)
    points = np.array(
        [
            edge.TransformIndexToPhysicalPoint(row[::-1].tolist())
            for row in np.argwhere(sitk.GetArrayViewFromImage(edge) != 0)
        ]
    )
    design = np.column_stack((2 * points, np.ones(len(points))))
    coeff = np.linalg.lstsq(design, np.square(points).sum(axis=1), rcond=None)[0]
    radius = np.sqrt(coeff[:3] @ coeff[:3] + coeff[3])
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        errors = {b.name: b.error for b in graph.processing_blocks() if b.state != "pass"}
        assert not errors
        comparison = graph.blocks["comparison"].last_result.outputs["image"]
        baseline = graph.blocks["source_view"].last_result.outputs["image"]
        (row,) = graph.filmstrip.snapshot()
        assert row["state"] == "pass" and row["override"] is not None
        assert metadata(comparison)["ticket"] == row["ticket"]
        assert comparison.shape == (25, 53)
        for block_id, expected, offset in (("otsu", fill, 0), ("canny", edge, 28)):
            output = graph.blocks[block_id].last_result.outputs["image"].image
            assert same_geometry(output, cbct, tolerance=0)
            mask = sitk.GetArrayViewFromImage(expected) != 0
            np.testing.assert_array_equal(sitk.GetArrayViewFromImage(output), mask)
            panel = comparison[:, offset : offset + 25]
            np.testing.assert_array_equal(panel[~mask[11]], baseline[~mask[11]])
            assert np.any(panel[mask[11]] > baseline[mask[11]])
        filled = graph.blocks["otsu_sphere"].last_result.outputs
        assert filled["radius"] == pytest.approx(shape.GetEquivalentSphericalRadius(1))
        assert filled["radius"] == pytest.approx(2.458862, rel=1e-5)
        assert filled["info"]["sample_count"] == 684
        assert filled["info"]["center_xyz"] == pytest.approx(shape.GetCentroid(1))
        fitted = graph.blocks["canny_sphere"].last_result.outputs
        assert fitted["radius"] == pytest.approx(radius, rel=1e-8)
        assert fitted["radius"] == pytest.approx(1.990, abs=0.0005)
        assert fitted["center"]["points_xyz"][0] == pytest.approx(coeff[:3], abs=1e-9)
        assert fitted["info"]["sample_count"] == len(points) == 198
        assert fitted["info"]["rms_radial_residual"] == pytest.approx(0.140, abs=0.0005)
    finally:
        graph.close()
