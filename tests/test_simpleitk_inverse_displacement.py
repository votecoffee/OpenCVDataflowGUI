"""Verify physical inverse mapping, coverage and failure gates."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.simpleitk_deformable import DISPLACEMENT_MODEL
from opencv_dataflow.simpleitk_image import MedicalImage, geometry, same_geometry

sitk = pytest.importorskip("SimpleITK")

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/inverse_displacement"


def test_inverse_uses_a_bound_moving_grid_with_swapped_axes():
    vectors = np.zeros((9, 13, 2), dtype=np.float64)
    vectors[:] = [2.3, -4.7]
    native = sitk.GetImageFromArray(vectors, isVector=True)
    native.SetSpacing((0.8, 1.3))
    native.SetOrigin((3.2, -4.1))
    native.SetDirection((0.0, -1.0, 1.0, 0.0))
    reference = sitk.Image([9, 13], sitk.sitkUInt8)
    reference.SetSpacing((1.3, 0.8))
    reference.SetOrigin((5.5, -8.8))
    reference.SetDirection((-1.0, 0.0, 0.0, 1.0))
    descriptor = {
        "model": DISPLACEMENT_MODEL,
        "direction": "fixed_to_moving",
        "moving_grid": geometry(reference),
    }
    packet = ValuePacket(MedicalImage(native), {"medical_displacement": descriptor})
    block = builtin_registry().create(
        "sitk.invert_displacement", parameters={"relaxation": 1.0, "tolerance": 1e-9}
    )
    result = block.execute({"displacement": packet})
    assert block.state == "pass", block.error
    inverse_image = result.outputs["displacement"].image
    assert same_geometry(inverse_image, reference, tolerance=0)
    reverse = sitk.GetArrayFromImage(inverse_image)
    np.testing.assert_allclose(reverse, np.broadcast_to([-2.3, 4.7], reverse.shape), atol=1e-9)
    assert result.outputs["info"]["valid_fraction"] == 1.0
    assert result.payloads["displacement"]["medical_displacement"]["moving_grid"] == geometry(
        native
    )
    wrong_ref = MedicalImage(sitk.Image([9, 13], sitk.sitkUInt8))
    assert block.execute({"displacement": packet, "reference": wrong_ref}) is None
    assert "differs from the bound moving grid" in block.error


def test_inverse_withholds_incomplete_field_unless_partial_coverage_is_enabled():
    vectors = np.zeros((8, 10, 2))
    vectors[..., 0] = 2
    field = MedicalImage(sitk.GetImageFromArray(vectors, isVector=True))
    block = builtin_registry().create(
        "sitk.invert_displacement", parameters={"relaxation": 1.0, "tolerance": 1e-8}
    )
    failed = block.execute({"displacement": field})
    assert block.state == "fail"
    assert failed.outputs["displacement"] is NO_VALUE
    info = failed.outputs["info"]
    assert info["valid_voxels"] == 64 and info["valid_fraction"] == 0.8
    mask = sitk.GetArrayFromImage(failed.outputs["valid_mask"].image)
    assert not mask[:, :2].any() and mask[:, 2:].all()
    diagnostics = sitk.GetArrayFromImage(failed.outputs["residual"].image)
    np.testing.assert_allclose(diagnostics[:, :2], np.broadcast_to([2, 1], (8, 2)))

    block.parameters["minimum_valid_fraction"] = 0.75
    partial = block.execute({"displacement": field})
    assert block.state == "pass"
    assert partial.outputs["info"]["status"] == "partial"
    reverse = sitk.GetArrayFromImage(partial.outputs["displacement"].image)
    np.testing.assert_allclose(reverse[:, :2], 0.0)
    np.testing.assert_allclose(reverse[:, 2:, 0], -2.0)


def test_inverse_rejects_nonpositive_forward_jacobians():
    _, x = np.indices((9, 12), dtype=float)
    vectors = np.stack((-2 * x, np.zeros_like(x)), axis=-1)
    field = MedicalImage(sitk.GetImageFromArray(vectors, isVector=True))
    block = builtin_registry().create("sitk.invert_displacement")
    result = block.execute({"displacement": field})
    assert block.state == "fail"
    assert result.outputs["displacement"] is NO_VALUE
    assert result.outputs["valid_mask"] is NO_VALUE
    assert result.outputs["info"]["forward_fold_voxels"] == 108
    assert result.fail_reasons[0]["code"] == "forward_displacement_folded"


def test_saved_inverse_mri_project_restores_labels_on_the_original_grid(tmp_path):
    registry = builtin_registry()
    original = Graph.load(_EXAMPLE / "hippocampus_001.json", registry)
    saved = tmp_path / "inverse.json"
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        output = graph.blocks["inverse"].last_result.outputs
        assert output["info"]["valid_voxels"] == 62475
        assert output["info"]["maximum_residual"] <= 0.005
        forward = graph.blocks["known_field"].last_result.outputs["image"].image
        f = sitk.DisplacementFieldTransform(sitk.Image(forward))
        g = sitk.DisplacementFieldTransform(sitk.Image(output["displacement"].image))
        for point in ((-11.0, -17.0, 16.0), (-18.0, -26.0, 18.0), (-22.0, -27.0, 19.0)):
            assert (
                np.linalg.norm(np.subtract(f.TransformPoint(g.TransformPoint(point)), point))
                <= 0.005
            )
        assert graph.blocks["after"].last_result.outputs["metrics"]["dice"] > 0.98
    finally:
        graph.close()
