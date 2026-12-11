"""Verify geodesic level-set evolution and the saved medical example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def geodesic(**parameters):
    return builtin_registry().create("sitk.geodesic_contour", parameters=parameters)


def test_2d_contour_locks_onto_a_synthetic_edge():
    yy, xx = np.ogrid[-20:21, -20:21]
    radii_squared = yy**2 + xx**2
    truth, initial = radii_squared <= 81, radii_squared <= 25
    image = sitk.GetImageFromArray(truth.astype(np.float32) * 80)
    image.SetSpacing((1.2, 1.2))
    image.SetOrigin((4, -6))
    image.SetDirection((0.0, -1.0, 1.0, 0.0))
    image.SetMetaData("fixture", "disk")
    mask = sitk.GetImageFromArray(initial.astype(np.uint8))
    mask.CopyInformation(image)

    tool = geodesic(max_iterations=36, propagation=0.7, max_rms_error=0)
    result = tool.execute({"image": MedicalImage(image), "initial": MedicalImage(mask)})
    assert tool.state == "pass", tool.error
    for name in ("image", "level_set", "potential"):
        native = result.outputs[name].image
        assert same_geometry(image, native, tolerance=0)
        assert native.GetMetaData("fixture") == "disk"
    output = sitk.GetArrayFromImage(result.outputs["image"].image)
    field = sitk.GetArrayFromImage(result.outputs["level_set"].image)
    potential = sitk.GetArrayFromImage(result.outputs["potential"].image)
    assert output.dtype == np.uint8 and field.dtype == potential.dtype == np.float32
    np.testing.assert_array_equal(output, field <= 0)
    assert potential[20, 20] > potential[20, 29] >= 0
    dice = 2 * np.count_nonzero(truth & (output != 0)) / (truth.sum() + output.sum())
    assert dice > 0.9
    info = result.outputs["info"]
    assert info["iterations"] == 36 and not info["rms_within_limit"]
    assert info["potential_source"] == "gradient"


def test_signed_field_and_supplied_potential_keep_source_ticket_and_stop_at_rms():
    yy, xx = np.ogrid[-6:7, -6:7]
    signed = np.sqrt(xx**2 + yy**2) - 3.0
    field = MedicalImage(sitk.GetImageFromArray(signed))
    source = MedicalImage(sitk.GetImageFromArray(np.zeros_like(signed)))
    potential = MedicalImage(sitk.GetImageFromArray(np.ones_like(signed) * 0.75))
    clock = TicketClock()
    inputs = {
        "image": ValuePacket(source, {"ticket": clock.issue("source", "fixed", "current")}),
        "initial": ValuePacket(field, {"ticket": clock.issue("field", "fixed", "template")}),
        "potential": potential,
    }
    strict = geodesic(initial_mode="signed_level_set")
    assert strict.execute(inputs) is None
    assert "different tickets" in strict.error
    assert not strict.current_emissions

    tool = geodesic(
        initial_mode="signed_level_set", input_alignment="physical_grid", max_rms_error=2.0
    )
    result = tool.execute(inputs)
    assert tool.state == "pass", tool.error
    assert result.outputs["info"]["potential_source"] == "input"
    assert result.outputs["info"]["rms_within_limit"]
    assert result.outputs["info"]["iterations"] < tool.parameters["max_iterations"]
    assert result.payloads["level_set"]["ticket"]["value"] == "current"
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["potential"].image), 0.75)


def test_invalid_initial_and_potential_are_rejected():
    source = MedicalImage(sitk.Image(9, 7, sitk.sitkUInt8))
    mask = sitk.Image(9, 7, sitk.sitkUInt8)
    tool = geodesic()
    assert tool.execute({"image": source, "initial": MedicalImage(mask)}) is None
    assert "foreground and background" in tool.error
    mask[4, 3] = 1
    initial = MedicalImage(mask)
    wrong = sitk.GetImageFromArray(np.full((7, 9), 1.1))
    assert (
        tool.execute({"image": source, "initial": initial, "potential": MedicalImage(wrong)})
        is None
    )
    assert "between 0 and 1" in tool.error
    wrong.SetOrigin((1, 1))
    assert (
        tool.execute({"image": source, "initial": initial, "potential": MedicalImage(wrong)})
        is None
    )
    assert "exact reference grid" in tool.error
    assert not tool.current_emissions


def test_cancellation_during_native_iteration_does_not_emit_a_partial_mask():
    image = sitk.Image(31, 25, sitk.sitkFloat32)
    mask = image > 1
    mask[12:19, 9:16] = 1
    tool = geodesic(max_iterations=50, max_rms_error=0)
    checks = 0

    def cancel_on_iteration():
        nonlocal checks
        checks += 1
        return checks > 1

    assert (
        tool.execute(
            {"image": MedicalImage(image), "initial": MedicalImage(mask)},
            cancelled=cancel_on_iteration,
        )
        is None
    )
    assert checks >= 2
    assert "Geodesic contour stopped" in tool.error
    assert not tool.current_emissions


def test_saved_edge_guided_contour_matches_native_field_and_reviews_mri(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    path = root / "geodesic_fast_marching/mri_geodesic_contour.json"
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
    gradient = sitk.GradientMagnitudeRecursiveGaussian(sitk.Cast(mri, sitk.sitkFloat64), 0.7)
    speed = sitk.Sigmoid(gradient, alpha=-3.0, beta=8.0, outputMaximum=1.0)
    arrivals = sitk.FastMarching(
        sitk.Cast(speed, sitk.sitkFloat64), trialPoints=[(18, 37, 11)], stoppingValue=6.0
    )
    times = sitk.GetArrayViewFromImage(arrivals)
    front = (times >= 0) & (times <= 6.0) & (sitk.GetArrayViewFromImage(speed) > 0)
    native_front = sitk.GetImageFromArray(front.astype(np.uint8))
    native_front.CopyInformation(mri)
    start = sitk.SignedMaurerDistanceMap(
        native_front, insideIsPositive=False, squaredDistance=False, useImageSpacing=True
    )
    field = sitk.GeodesicActiveContourLevelSet(
        start,
        sitk.Cast(speed, sitk.sitkFloat32),
        propagationScaling=1.2,
        curvatureScaling=0.2,
        advectionScaling=0.5,
        numberOfIterations=40,
    )
    final = sitk.GetArrayViewFromImage(field) <= 0

    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        result = graph.blocks["contour"].last_result.outputs
        for name in ("image", "level_set", "potential"):
            assert same_geometry(result[name].image, mri, tolerance=0)
        np.testing.assert_allclose(
            sitk.GetArrayViewFromImage(result["level_set"].image),
            sitk.GetArrayViewFromImage(field),
            atol=1e-6,
        )
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(result["image"].image), final)
        assert result["info"]["potential_source"] == "input"
        assert result["info"]["iterations"] == 40
        assert not result["info"]["rms_within_limit"]

        joined = graph.blocks["comparison"].last_result.outputs["image"]
        (row,) = graph.filmstrip.snapshot()
        assert row["state"] == "pass" and row["override"] is not None
        assert metadata(joined)["ticket"] == row["ticket"]
        assert joined.shape == (51, 73)
        baseline = sitk.GetArrayViewFromImage(mri)[11]
        checks = (("before", front, 283, 278, 0), ("after", final, 1137, 825, 38))
        for block, mask, count, intersection, offset in checks:
            assert int(mask.sum()) == count
            assert int((truth & mask).sum()) == intersection
            metrics = graph.blocks[block].last_result.outputs["metrics"]
            assert metrics["predicted_voxels"] == count
            assert metrics["reference_voxels"] == int(truth.sum()) == 1324
            assert metrics["dice"] == pytest.approx(2 * intersection / (count + truth.sum()))
            panel = joined[:, offset : offset + 35]
            np.testing.assert_array_equal(panel[~mask[11]], baseline[~mask[11]])
            assert np.all(panel[mask[11]] > baseline[mask[11]])
    finally:
        graph.close()
