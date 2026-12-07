"""Verify geodesic level-set evolution and the saved medical example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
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


def test_saved_mri_evolves_a_fast_marching_mask_and_measures_expert_overlap(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "geodesic.json"
    graph = Graph.load(root / "geodesic_contour/hippocampus_001.json", registry)
    try:
        graph.save(saved)
    finally:
        graph.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        before, after = (
            graph.blocks[name].last_result.outputs["metrics"] for name in ("before", "after")
        )
        assert before["predicted_voxels"] == 123 and after["predicted_voxels"] == 464
        assert before["reference_voxels"] == after["reference_voxels"] == 1324
        assert after["dice"] > before["dice"]
        review = graph.blocks["review"].last_result
        assert review.outputs["plane"]["center_xyz"] == [-19, -38, 12]
        assert review.outputs["mask"][48, 48] == 255
    finally:
        graph.close()
