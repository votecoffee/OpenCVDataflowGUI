"""Replay a saved MRI round trip through the verified reverse field."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_image import same_geometry

sitk = pytest.importorskip("SimpleITK")


def test_inverse_notebook_replays_mri_and_labels_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    project = root / "inverse_displacement_notebook/mri_inverse_roundtrip.json"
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

        def outputs(key):
            return graph.blocks[key].last_result.outputs

        inverse = outputs("inverse")
        info = inverse["info"]
        assert info["status"] == "complete"
        assert info["valid_voxels"] == info["target_voxels"] == 62475
        assert info["forward_fold_voxels"] == 0
        reverse_field = inverse["displacement"].image
        assert same_geometry(reverse_field, outputs("warped")["image"].image, tolerance=0)
        assert same_geometry(inverse["residual"].image, reverse_field, tolerance=0)
        assert sitk.GetArrayViewFromImage(inverse["valid_mask"].image).all()
        residual = sitk.GetArrayViewFromImage(inverse["residual"].image)
        assert 0 < residual.max() <= 0.005
        assert residual.max() == pytest.approx(info["maximum_valid_residual"])
        forward_field = outputs("forward")["image"].image
        forward = sitk.DisplacementFieldTransform(sitk.Image(forward_field))
        reverse = sitk.DisplacementFieldTransform(sitk.Image(reverse_field))
        # Evaluate the two native transforms independently on interior and boundary samples.
        indices = ((0, 0, 0), (34, 50, 34), (17, 25, 15), (8, 13, 15), (29, 42, 22))
        for x, y, z in indices:
            point = reverse_field.TransformIndexToPhysicalPoint((x, y, z))
            returned = forward.TransformPoint(reverse.TransformPoint(point))
            error = np.linalg.norm(np.subtract(returned, point))
            assert error == pytest.approx(residual[z, y, x], abs=1e-10)

        truth = outputs("truth")["image"].image
        restored = outputs("restored_labels")["image"].image
        warped = outputs("warped_labels")["image"].image
        expected = sitk.Resample(warped, truth, reverse, sitk.sitkNearestNeighbor)
        assert same_geometry(restored, truth, tolerance=0)
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(restored), sitk.GetArrayViewFromImage(expected)
        )
        before, after = (outputs(key)["metrics"]["dice"] for key in ("before", "after"))
        assert before == pytest.approx(0.760, abs=0.001)
        assert after == pytest.approx(0.989, abs=0.002)

        panel = outputs("comparison")["image"]
        assert panel.shape == (51, 111)
        for start, key in ((0, "fixed_view"), (38, "warped_view"), (76, "restored_view")):
            np.testing.assert_array_equal(panel[:, start : start + 35], outputs(key)["image"])
        assert np.ptp(outputs("residual_view")["image"]) > 0
        rows = [row for row in graph.filmstrip.snapshot() if row["override"] is not None]
        assert len(rows) == 1 and rows[0]["state"] == "pass"
        assert rows[0]["ticket"] == metadata(panel)["ticket"]
    finally:
        graph.close()
