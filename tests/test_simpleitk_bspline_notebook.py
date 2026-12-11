"""Verify the B-spline MRI example and its physical deformation diagnostics."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_image import same_geometry

sitk = pytest.importorskip("SimpleITK")


def test_bspline_mri_quality_replays_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/bspline_notebook"
    project = root / "mri_bspline_quality.json"
    saved = tmp_path / project.name
    registry = builtin_registry()
    original = Graph.load(project, registry)
    try:
        original.save(saved)
    finally:
        original.close()

    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.set_run_profile("balanced")
        graph.run()
        assert not {
            block.id: block.error for block in graph.processing_blocks() if block.state != "pass"
        }

        def result(key):
            return graph.blocks[key].last_result.outputs

        fit = result("register")
        assert fit["info"]["execution_mode"] == "isolated"
        field = fit["displacement"].image
        moving = result("moved_labels")["image"].image
        truth = result("truth")["image"].image
        recovered = result("recover_labels")["image"].image
        assert same_geometry(field, truth, tolerance=0)
        assert same_geometry(recovered, truth, tolerance=0)
        transform = sitk.DisplacementFieldTransform(sitk.Image(field))
        expected_labels = sitk.Resample(moving, truth, transform, sitk.sitkNearestNeighbor)
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(recovered), sitk.GetArrayViewFromImage(expected_labels)
        )
        before, after = (result(key)["metrics"]["dice"] for key in ("before", "after"))
        assert before == pytest.approx(0.760, abs=0.001)
        assert after == pytest.approx(0.950, abs=0.005)
        forward = sitk.DisplacementFieldTransform(sitk.Image(result("known")["image"].image))
        points = (
            (-11.0, -17.0, 16.0),
            (-18.0, -26.0, 18.0),
            (-22.0, -27.0, 19.0),
            (-31.0, -37.0, 24.0),
        )
        errors = [
            np.linalg.norm(
                np.asarray(forward.TransformPoint(transform.TransformPoint(point))) - point
            )
            for point in points
        ]
        assert max(errors) < 0.65

        quality = result("quality")
        jacobian = quality["jacobian"].image
        assert same_geometry(jacobian, field, tolerance=0)
        direction = np.asarray(field.GetDirection()).reshape(3, 3)
        vectors = sitk.GetArrayViewFromImage(field) @ np.linalg.inv(direction).T
        gradients = np.gradient(vectors, *reversed(field.GetSpacing()), axis=(0, 1, 2))
        expected = np.linalg.det(np.stack(gradients[::-1], axis=-1) + np.eye(3))
        np.testing.assert_allclose(sitk.GetArrayViewFromImage(jacobian), expected, atol=1e-10)
        assert quality["info"]["minimum"] == pytest.approx(0.765, abs=0.004)
        assert quality["info"]["maximum"] == pytest.approx(1.326, abs=0.004)
        assert quality["info"]["selected_voxels"] == 62475
        assert quality["info"]["fold_voxels"] == quality["info"]["out_of_range_voxels"] == 0
        for key in ("fold_mask", "range_mask"):
            assert same_geometry(quality[key].image, field, tolerance=0)
            assert not sitk.GetArrayViewFromImage(quality[key].image).any()

        review = result("comparison")["image"]
        assert review.shape == (51, 111)
        for start, key in ((0, "moving_view"), (38, "aligned_view"), (76, "jacobian_view")):
            np.testing.assert_array_equal(review[:, start : start + 35], result(key)["image"])
        rows = [row for row in graph.filmstrip.snapshot() if row["override"] is not None]
        assert len(rows) == 1 and rows[0]["state"] == "pass"
        assert rows[0]["ticket"] == metadata(review)["ticket"]
    finally:
        graph.close()
