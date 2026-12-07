"""Verify physical affine registration and the coarse-to-fine MRI project."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def test_affine_2d_preserves_an_initial_matrix_about_a_custom_pivot():
    y, x = np.indices((54, 64))
    values = (
        69 * np.exp(-((x - 18) ** 2 + 1.5 * (y - 17) ** 2) / 53)
        + 43 * np.exp(-(1.4 * (x - 40) ** 2 + (y - 34) ** 2) / 38)
        + 29 * np.exp(-((x - 36) ** 2 + (y - 14) ** 2) / 24)
    ).astype(np.float32)
    fixed = sitk.GetImageFromArray(values)
    fixed.SetSpacing((1.25, 0.85))
    fixed.SetDirection((0, -1, 1, 0))
    fixed.SetOrigin((48, -18))
    center = (25.0, 20.0)
    known = sitk.AffineTransform((1.07, 0.04, -0.03, 0.95), (2, -1), center)
    moving = sitk.Resample(fixed, fixed, known.GetInverse(), sitk.sitkLinear)
    seed = [[1.03, 0.01, 1.1], [-0.01, 0.98, 0.0], [0.0, 0.0, 1.0]]
    block = builtin_registry().create(
        "sitk.register_affine",
        parameters={"center_xyz": list(center), "initial_transform": seed, "min_step": 0.0001},
    )
    result = block.execute({"fixed": MedicalImage(fixed), "moving": MedicalImage(moving)})
    assert block.state == "pass", block.error
    outputs = result.outputs
    matrix = np.asarray(outputs["transform"])
    info = outputs["info"]
    np.testing.assert_allclose(info["initial_transform"], seed, atol=1e-12)
    assert info["center_xyz"] == list(center)
    assert info["determinant"] == pytest.approx(np.linalg.det(matrix[:2, :2]))
    np.testing.assert_allclose(matrix[:2, 2], outputs["offset_xyz"])
    np.testing.assert_allclose(matrix[:2, :2].ravel(), known.GetMatrix(), atol=0.012)
    assert same_geometry(outputs["image"].image, fixed, tolerance=0)
    for index in ((18, 17), (40, 34), (36, 14)):
        point = fixed.TransformIndexToPhysicalPoint(index)
        np.testing.assert_allclose(
            (matrix @ [*point, 1])[:2], known.TransformPoint(point), atol=0.11
        )


@pytest.mark.parametrize(
    ("seed", "message"),
    [
        ([], "connected initial transform is empty"),
        (np.eye(4).tolist(), "matrix dimension must match"),
        ([[1, 0, 0], [0, 0, 0], [0, 0, 1]], "invertible finite"),
    ],
)
def test_affine_rejects_invalid_connected_initial_matrices(seed, message):
    image = MedicalImage(sitk.GetImageFromArray(np.arange(42, dtype=np.float32).reshape(6, 7)))
    block = builtin_registry().create("sitk.register_affine")
    assert block.execute({"fixed": image, "moving": image, "initial_transform": seed}) is None
    assert message in block.error
    assert not block.current_emissions


def test_affine_rejects_a_transform_for_a_different_moving_ticket():
    image = MedicalImage(sitk.GetImageFromArray(np.arange(42, dtype=np.float32).reshape(6, 7)))
    clock = TicketClock()
    current = clock.issue("source", "fixed", "current")
    previous = clock.issue("source", "fixed", "previous")
    block = builtin_registry().create("sitk.register_affine")
    inputs = {
        "fixed": image,
        "moving": ValuePacket(image, {"ticket": current}),
        "initial_transform": ValuePacket(np.eye(3).tolist(), {"ticket": previous}),
    }
    assert block.execute(inputs) is None
    assert "Initial transform and moving have different tickets" in block.error
    assert not block.current_emissions


def test_affine_mri_example_refines_similarity_fit_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "affine-registration.json"
    original = Graph.load(root / "affine_registration/hippocampus_001.json", registry)
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        coarse = graph.blocks["register"].last_result.outputs
        fit = graph.blocks["refine"].last_result.outputs
        np.testing.assert_allclose(
            fit["info"]["initial_transform"], coarse["transform"], atol=1e-12
        )
        assert fit["info"]["transform_direction"] == "fixed_to_moving"
        assert fit["info"]["metric_value"] < coarse["info"]["metric_value"]
        applied = graph.blocks["shift_image"].parameters["output_to_input"]
        known = np.linalg.inv(applied)
        points = np.array([[-18, -26, 18, 1], [-12, -20, 15, 1], [-5, -6, 6, 1], [-31, -45, 25, 1]])
        start, end = [
            np.linalg.norm((points @ (np.asarray(out["transform"]) - known).T)[:, :3], axis=1).max()
            for out in (coarse, fit)
        ]
        assert end < 0.3
        assert end < 0.25 * start
        before, after = [
            graph.blocks[n].last_result.outputs["metrics"]["dice"] for n in ("before", "after")
        ]
        assert before == pytest.approx(0.688, abs=0.002)
        assert after > 0.96
    finally:
        graph.close()
