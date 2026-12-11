"""Verify weighted landmark fitting and the saved medical registration pipeline."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_coordinates import MEDICAL_COORDINATE_MODEL
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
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


def test_saved_rigid_example_recovers_mri_labels_and_verified_transform(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    path = root / "landmark_notebook/mri_rigid_landmarks.json"
    registry = builtin_registry()
    saved = tmp_path / path.name
    graph = Graph.load(path, registry)
    try:
        graph.save(saved)
    finally:
        graph.close()

    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        errors = {b.name: b.error for b in graph.processing_blocks() if b.state != "pass"}
        assert not errors
        fixed = graph.blocks["fixed"].last_result.outputs["image"]
        moving = graph.blocks["moving"].last_result.outputs["image"]
        params = graph.blocks["fit"].parameters
        x = np.asarray(params["fixed_points_xyz"])[:4]
        y = np.asarray(params["moving_points_xyz"])[:4]
        native = sitk.LandmarkBasedTransformInitializer(
            sitk.VersorRigid3DTransform(), x.ravel().tolist(), y.ravel().tolist()
        )
        fit = graph.blocks["fit"].last_result.outputs
        transform = np.asarray(fit["transform"])
        checks = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-14.0, -17.0, 24.0]])
        native_checks = [native.TransformPoint(point.tolist()) for point in checks]
        np.testing.assert_allclose(
            checks @ transform[:3, :3].T + transform[:3, 3], native_checks, atol=1e-9
        )
        assert fit["info"]["included_count"] == 4 and fit["info"]["rms_error"] < 1e-10
        assert fit["residuals"][-1] == pytest.approx(5.0)
        assert graph.blocks["before"].last_result.outputs["metrics"]["dice"] == 0.0
        assert graph.blocks["after"].last_result.outputs["metrics"]["dice"] == 1.0
        actual = graph.blocks["aligned_labels"].last_result.outputs["image"].image
        labels = graph.blocks["labels"].last_result.outputs["image"].image
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(actual), sitk.GetArrayViewFromImage(labels)
        )
        assert same_geometry(labels, actual, tolerance=0)
        comparison = graph.blocks["comparison"].last_result.outputs["image"]
        (entry,) = graph.filmstrip.snapshot()
        assert entry["state"] == "pass" and entry["override"] is not None
        assert metadata(comparison)["ticket"] == entry["ticket"]
        assert comparison.shape == (51, 73)
        np.testing.assert_array_equal(
            comparison[:, 38:], sitk.GetArrayViewFromImage(fixed.image)[11]
        )

        record_path = tmp_path / "verified.transform.json"
        saver = registry.create("sitk.save_transform", parameters={"path": str(record_path)})
        assert saver.execute({"record": fit["transform_record"]})
        digest = saver.last_result.outputs["info"]["sha256"]
        frozen = record_path.read_bytes()
        assert saver.execute({"record": fit["transform_record"]}) is None
        assert record_path.read_bytes() == frozen
        loader = registry.create(
            "sitk.load_transform",
            parameters={
                "path": str(record_path),
                "expected_sha256": digest,
            },
        )
        loaded = loader.execute({}).outputs["record"]
        assert loaded == fit["transform_record"]
        resampler = registry.create("sitk.resample", parameters={"interpolation": "nearest"})
        supplied = {"image": moving, "reference": fixed, "transform": loaded}
        result = resampler.execute(supplied)
        assert resampler.state == "pass", resampler.error
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(result.outputs["image"].image)[11],
            sitk.GetArrayViewFromImage(fixed.image)[11],
        )
        altered = sitk.Image(fixed.image)
        altered.SetOrigin((0.0, 0.0, 0.0))
        assert resampler.execute({**supplied, "reference": MedicalImage(altered)}) is None
        assert "fixed grid differs" in resampler.error
        assert not resampler.current_emissions
    finally:
        graph.close()
