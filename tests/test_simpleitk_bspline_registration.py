"""Verify physical B-spline registration, field transport and label resampling."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/bspline_registration"


def _planar_pair():
    y, x = np.indices((27, 37))
    pixels = (np.exp(-((x - 11) ** 2 + (y - 9) ** 2) / 12) * 58).astype(np.float32)
    fixed = sitk.GetImageFromArray(pixels)
    fixed.SetOrigin((3.0, 5.0))
    fixed.SetSpacing((0.8, 1.2))
    fixed.SetDirection((0.0, -1.0, 1.0, 0.0))
    moving = sitk.Image(fixed)
    moving.SetOrigin((5.4, 1.4))
    return MedicalImage(fixed), MedicalImage(moving)


def test_bspline_displacement_uses_physical_axes_and_rejects_a_stale_moving_grid():
    registry = builtin_registry()
    fixed, moving = _planar_pair()
    block = registry.create("sitk.register_bspline", parameters={"iterations": 15})
    result = block.execute({"fixed": fixed, "moving": moving})
    assert block.state == "pass", block.error
    field = result.outputs["displacement"]
    assert same_geometry(field.image, fixed.image, tolerance=0)
    vectors = sitk.GetArrayFromImage(field.image)
    assert vectors.shape == (27, 37, 2) and vectors.dtype == np.float64
    np.testing.assert_allclose(vectors, np.broadcast_to([2.4, -3.6], vectors.shape), atol=1e-6)
    assert result.outputs["info"]["initial_offset_xyz"] == pytest.approx([2.4, -3.6])
    assert result.outputs["info"]["coefficient_count"] == 50

    resample = registry.create("sitk.resample")
    packet = ValuePacket(field, result.payloads["displacement"])
    output = resample.execute({"image": moving, "reference": fixed, "displacement": packet})
    assert resample.state == "pass", resample.error
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(output.outputs["image"].image),
        sitk.GetArrayFromImage(fixed.image),
        atol=1e-5,
    )
    assert same_geometry(field.image, fixed.image, tolerance=0)

    assert resample.execute({"image": fixed, "reference": fixed, "displacement": packet}) is None
    assert "different moving grid" in resample.error
    assert not resample.current_emissions

    shifted = sitk.Image(field.image)
    shifted.SetOrigin((3.25, 5.0))
    assert (
        resample.execute(
            {"image": moving, "reference": fixed, "displacement": MedicalImage(shifted)}
        )
        is None
    )
    assert "exact reference grid" in resample.error


@pytest.mark.parametrize(
    ("mesh", "message"),
    [([2, 2, 2], "mesh dimension"), ([100, 100], "exceeds 4096"), ([0, 2], "positive integer")],
)
def test_bspline_rejects_invalid_meshes_before_native_execution(mesh, message):
    registry = builtin_registry()
    fixed, moving = _planar_pair()
    block = registry.create("sitk.register_bspline", parameters={"mesh_size_xyz": mesh})
    assert block.execute({"fixed": fixed, "moving": moving}) is None
    assert message in block.error
    assert not block.current_emissions


def test_bspline_saved_mri_applies_a_physical_field_to_expert_labels(tmp_path):
    registry = builtin_registry()
    saved = tmp_path / "bspline.json"
    original = Graph.load(_EXAMPLE / "hippocampus_001.json", registry)
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks()), [
            (node.id, node.error) for node in graph.processing_blocks() if node.state != "pass"
        ]
        output = graph.blocks["register"].last_result.outputs
        field = output["displacement"].image
        fixed = graph.blocks["mri"].last_result.outputs["image"].image
        assert same_geometry(field, fixed, tolerance=0)
        assert field.GetPixelID() == sitk.sitkVectorFloat64
        assert output["info"]["execution_mode"] == "isolated"
        assert output["info"]["mesh_size_xyz"] == [3, 3, 3]
        assert output["info"]["coefficient_count"] == 648
        assert output["info"]["transform_direction"] == "fixed_to_moving"
        record = output["transform_record"]
        assert record["fit"]["diagnostics"]["execution_mode"] == "isolated"
        replay = registry.create("sitk.resample", parameters={"resampling_settings": "record"})
        moving = graph.blocks["shift_image"].last_result.outputs["image"]
        replayed = replay.execute(
            {"image": moving, "reference": MedicalImage(fixed), "transform": record}
        )
        assert replay.state == "pass", replay.error
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(replayed.outputs["image"].image),
            sitk.GetArrayFromImage(output["image"].image),
        )
        assert 0.0 < output["info"]["max_displacement"] < 10.0
        recovery = sitk.DisplacementFieldTransform(sitk.Image(field))
        truth = graph.blocks["known_field"].last_result.outputs["image"].image
        applied = sitk.DisplacementFieldTransform(sitk.Image(truth))
        points = (
            (-11.0, -17.0, 16.0),
            (-18.0, -26.0, 18.0),
            (-22.0, -27.0, 19.0),
            (-31.0, -37.0, 24.0),
        )
        errors = [
            np.linalg.norm(np.subtract(applied.TransformPoint(recovery.TransformPoint(p)), p))
            for p in points
        ]
        assert max(errors) < 1.0
        before, after = [
            graph.blocks[n].last_result.outputs["metrics"]["dice"] for n in ("before", "after")
        ]
        assert before == pytest.approx(0.760, abs=0.002)
        assert after > 0.93
    finally:
        graph.close()
