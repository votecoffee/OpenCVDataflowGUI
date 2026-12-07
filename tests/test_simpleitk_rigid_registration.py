"""Verify physical rotation about a pivot and registration with saved MRI data."""

import math
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")


def test_rigid_2d_matches_grid_centers_with_a_custom_rotation_pivot():
    y, x = np.indices((37, 45))
    values = (
        68 * np.exp(-((x - 12) ** 2 + 1.5 * (y - 17) ** 2) / 28)
        + 45 * np.exp(-(1.4 * (x - 30) ** 2 + (y - 26) ** 2) / 21)
    ).astype(np.float32)
    fixed = sitk.GetImageFromArray(values)
    fixed.SetSpacing((1.2, 0.8))
    fixed.SetDirection((0, -1, 1, 0))
    fixed.SetOrigin((50, -20))
    reference = sitk.Image(fixed)
    reference.SetOrigin((53, -23))
    pivot = (36.0, -5.0)

    known = sitk.Euler2DTransform()
    known.SetCenter(pivot)
    known.SetAngle(math.radians(8))
    fixed_center = fixed.TransformContinuousIndexToPhysicalPoint((22, 18))
    moving_center = reference.TransformContinuousIndexToPhysicalPoint((22, 18))
    known.SetTranslation(np.subtract(moving_center, known.TransformPoint(fixed_center)))
    moving = sitk.Resample(fixed, reference, known.GetInverse(), sitk.sitkLinear)

    block = builtin_registry().create(
        "sitk.register_rigid",
        parameters={"center_xyz": list(pivot), "initial_rotation_degrees": [8]},
    )
    result = block.execute({"fixed": MedicalImage(fixed), "moving": MedicalImage(moving)})
    assert block.state == "pass", block.error
    outputs = result.outputs
    matrix = np.asarray(outputs["transform"])
    info = outputs["info"]
    np.testing.assert_allclose(info["initial_offset_xyz"], known.TransformPoint((0, 0)), atol=1e-12)
    np.testing.assert_allclose(matrix[:2, :2].T @ matrix[:2, :2], np.eye(2), atol=1e-12)
    assert np.linalg.det(matrix[:2, :2]) == pytest.approx(1.0)
    assert info["center_xyz"] == list(pivot)
    assert info["rotation_degrees"] == pytest.approx([8], abs=0.15)
    assert info["rotation_order"] is None
    assert same_geometry(outputs["image"].image, fixed, tolerance=0)
    for index in ((17, 12), (22, 18), (30, 26)):
        point = fixed.TransformIndexToPhysicalPoint(index)
        np.testing.assert_allclose(
            (matrix @ [*point, 1])[:2], known.TransformPoint(point), atol=0.04
        )


def test_rigid_registration_rejects_a_pose_of_the_wrong_dimension():
    image = MedicalImage(sitk.GetImageFromArray(np.arange(42, dtype=np.float32).reshape(6, 7)))
    block = builtin_registry().create(
        "sitk.register_rigid", parameters={"initial_rotation_degrees": [1, 2, 3]}
    )
    assert block.execute({"fixed": image, "moving": image}) is None
    assert "Rotation angle count must match the image dimension" in block.error
    assert not block.current_emissions


def test_saved_rigid_mri_project_recovers_the_known_transform_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "rigid-registration.json"
    original = Graph.load(root / "rigid_registration/hippocampus_001.json", registry)
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        fit = graph.blocks["register"].last_result.outputs
        info = fit["info"]
        assert info["transform_direction"] == "fixed_to_moving"
        assert info["rotation_order"] == "xyz"
        assert info["center_xyz"] == [-18, -26, 18]
        assert info["metric_valid_points"] > 0
        applied = graph.blocks["shift_image"].parameters["output_to_input"]
        expected = np.linalg.inv(applied)
        points = np.array([[-18, -26, 18, 1], [-12, -20, 15, 1], [-5, -6, 6, 1], [-31, -45, 25, 1]])
        errors = (points @ (np.asarray(fit["transform"]) - expected).T)[:, :3]
        assert np.linalg.norm(errors, axis=1).max() < 0.25
        before, after = [
            graph.blocks[n].last_result.outputs["metrics"]["dice"] for n in ("before", "after")
        ]
        assert before == pytest.approx(0.461, abs=0.002)
        assert after > 0.965
        for name in ("moving_view", "aligned_view"):
            review = graph.blocks[name].last_result.outputs
            assert review["plane"]["center_xyz"] == [-18, -26, 15]
    finally:
        graph.close()
