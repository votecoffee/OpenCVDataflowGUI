"""Verify weighted landmark fitting and the saved medical registration pipeline."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MEDICAL_COORDINATE_MODEL, MedicalImage
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("model", ["rigid", "similarity", "affine"])
def test_weighted_landmark_models_recover_physical_matrices(dimension, model):
    basis = np.eye(dimension)
    rotation = basis.copy()
    rotation[:2, :2] = [[0.8, -0.6], [0.6, 0.8]]
    linear = rotation
    if model == "similarity":
        linear = 1.15 * rotation
    if model == "affine":
        linear = rotation @ np.diag(np.linspace(0.85, 1.2, dimension))
        linear[0, 1] += 0.08
    fixed = np.vstack((np.zeros(dimension), 10 * basis, 3 * np.ones(dimension))) + 1.0e8
    moving = fixed @ linear.T + np.linspace(-2, 5, dimension)
    moving[-1] += 20
    image = MedicalImage(sitk.Image([5] * dimension, sitk.sitkUInt8))
    params = {
        "model": model,
        "fixed_points_xyz": fixed.tolist(),
        "moving_points_xyz": moving.tolist(),
        "weights": [1] * (len(fixed) - 1) + [0],
    }
    block = builtin_registry().create("sitk.register_landmarks", parameters=params)
    result = block.execute({"fixed": image, "moving": image})
    assert block.state == "pass", block.error
    outputs = result.outputs
    transform = np.asarray(outputs["transform"])
    np.testing.assert_allclose(transform[:-1, :-1], linear, atol=1e-7)
    predicted = fixed[:-1] @ transform[:-1, :-1].T + transform[:-1, -1]
    np.testing.assert_allclose(predicted, moving[:-1], atol=2e-7, rtol=0)
    assert outputs["info"]["rms_error"] < 1e-7
    assert outputs["residuals"][-1] == pytest.approx(20 * np.sqrt(dimension), abs=1e-6)


def test_landmark_translation_uses_relative_weights():
    image = MedicalImage(sitk.Image([6, 6], sitk.sitkUInt8))
    block = builtin_registry().create(
        "sitk.register_landmarks",
        parameters={
            "model": "translation",
            "fixed_points_xyz": [[1, 2], [8, 5]],
            "moving_points_xyz": [[2, 5], [13, -4]],
            "weights": [3, 1],
        },
    )
    result = block.execute({"fixed": image, "moving": image})
    assert block.state == "pass", block.error
    transform = np.asarray(result.outputs["transform"])
    np.testing.assert_allclose(transform[:2, :2], np.eye(2))
    np.testing.assert_allclose(transform[:2, 2], [2, 0])
    assert result.outputs["info"]["rms_error"] == pytest.approx(np.sqrt(30))


def test_landmark_affine_rejects_collinear_points():
    image = MedicalImage(sitk.Image([6, 6], sitk.sitkUInt8))
    block = builtin_registry().create("sitk.register_landmarks", parameters={"model": "affine"})
    points = [[0, 0], [1, 2], [2, 4]]
    assert (
        block.execute(
            {"fixed": image, "moving": image, "fixed_points": points, "moving_points": points}
        )
        is None
    )
    assert "must span the image dimension" in block.error


def test_landmark_points_require_the_corresponding_frame_and_ticket():
    image = MedicalImage(sitk.Image([6, 6], sitk.sitkUInt8))
    clock = TicketClock()
    current = clock.issue("source", "fixed", "current")
    previous = clock.issue("source", "fixed", "previous")
    block = builtin_registry().create(
        "sitk.register_landmarks", parameters={"moving_frame_id": "moving", "model": "translation"}
    )
    doc = {"model": MEDICAL_COORDINATE_MODEL, "space": "physical", "points_xyz": [[2, 3]]}
    inputs = {
        "fixed": image,
        "fixed_points": [[1, 2]],
        "moving": ValuePacket(image, {"ticket": current}),
        "moving_points": ValuePacket({**doc, "frame_id": "foreign"}, {"ticket": current}),
    }
    assert block.execute(inputs) is None
    assert "different physical frames" in block.error
    inputs["moving_points"] = ValuePacket({**doc, "frame_id": "moving"}, {"ticket": previous})
    assert block.execute(inputs) is None
    assert "have different tickets" in block.error
    assert not block.current_emissions


def test_landmark_mri_example_hands_off_the_matrix_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "landmark-registration.json"
    original = Graph.load(root / "landmark_registration/hippocampus_001.json", registry)
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        seed = graph.blocks["register"].last_result.outputs
        fit = graph.blocks["refine"].last_result.outputs
        assert seed["info"]["included_count"] == 8
        assert seed["info"]["pair_count"] == 9
        assert seed["info"]["fixed_frame_id"] == "hippocampus.fixed"
        assert seed["residuals"][-1] > 5.0
        np.testing.assert_allclose(fit["info"]["initial_transform"], seed["transform"], atol=1e-12)
        applied = graph.blocks["shift_image"].parameters["output_to_input"]
        points = np.array([[-18, -26, 18, 1], [-12, -20, 15, 1], [-5, -6, 6, 1], [-31, -45, 25, 1]])
        errors = [
            np.linalg.norm(
                (points @ (np.asarray(out["transform"]) - np.linalg.inv(applied)).T)[:, :3], axis=1
            ).max()
            for out in (seed, fit)
        ]
        assert errors[0] < 0.85
        assert errors[1] < 0.3
        before, after = [
            graph.blocks[n].last_result.outputs["metrics"]["dice"] for n in ("before", "after")
        ]
        assert before == pytest.approx(0.688, abs=0.002)
        assert after > 0.96
    finally:
        graph.close()
