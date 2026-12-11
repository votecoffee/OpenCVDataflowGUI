"""Verify the saved multiresolution MRI replay in both execution modes."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_image import same_geometry

sitk = pytest.importorskip("SimpleITK")


def test_saved_registration_refines_landmark_seed_and_replays_in_owned_worker(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    project = root / "intensity_registration_notebook/mri_intensity_refinement.json"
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
        assert all(block.state == "pass" for block in graph.processing_blocks())
        seed = graph.blocks["seed"].last_result.outputs
        fitted = graph.blocks["refine"].last_result.outputs
        info = fitted["info"]
        np.testing.assert_allclose(info["initial_transform"], seed["transform"], atol=1e-12)
        assert info["execution_mode"] == "in_process"
        assert [entry["shrink_factor"] for entry in info["levels"]] == [4, 2, 1]
        assert [entry["smoothing_sigma"] for entry in info["levels"]] == [2.0, 1.0, 0.0]
        assert all(entry["metric_valid_points"] > 0 for entry in info["levels"])

        known = np.linalg.inv(graph.blocks["moving"].parameters["output_to_input"])
        sentinels = np.array(
            [[-18, -26, 18, 1], [-12, -20, 15, 1], [-5, -6, 6, 1], [-31, -45, 25, 1]]
        )
        initial_error = np.linalg.norm(
            (sentinels @ (np.asarray(seed["transform"]) - known).T)[:, :3], axis=1
        )
        final_error = np.linalg.norm(
            (sentinels @ (np.asarray(fitted["transform"]) - known).T)[:, :3], axis=1
        )
        assert initial_error.max() == pytest.approx(0.743, abs=0.001)
        assert final_error.max() < 0.25
        dice = [
            graph.blocks[key].last_result.outputs["metrics"]["dice"]
            for key in ("before", "initial", "after")
        ]
        assert dice[0] == pytest.approx(0.688, abs=0.001)
        assert dice[1] == pytest.approx(0.921, abs=0.001)
        assert dice[2] == pytest.approx(0.969, abs=0.003)

        joined = graph.blocks["comparison"].last_result.outputs["image"]
        rows = [row for row in graph.filmstrip.snapshot() if row["override"] is not None]
        assert joined.shape == (51, 73) and len(rows) == 1
        assert rows[0]["state"] == "pass" and metadata(joined)["ticket"] == rows[0]["ticket"]
        np.testing.assert_array_equal(
            joined[:, :35], graph.blocks["seed_view"].last_result.outputs["image"]
        )
        np.testing.assert_array_equal(
            joined[:, 38:], graph.blocks["fit_view"].last_result.outputs["image"]
        )

        aligned = graph.blocks["aligned_labels"].last_result.outputs["image"].image
        truth = graph.blocks["truth"].last_result.outputs["image"].image
        moved = graph.blocks["moved_labels"].last_result.outputs["image"].image
        linear = np.asarray(fitted["transform"])
        direct = sitk.AffineTransform(linear[:3, :3].ravel().tolist(), linear[:3, 3].tolist())
        expected = sitk.Resample(moved, truth, direct, sitk.sitkNearestNeighbor)
        assert same_geometry(aligned, truth, tolerance=0)
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(aligned), sitk.GetArrayViewFromImage(expected)
        )

        graph.blocks["refine"].parameters.update(execution_mode="isolated", worker_threads=2)
        graph.run()
        errors = {
            block.name: block.error for block in graph.processing_blocks() if block.state != "pass"
        }
        assert not errors
        isolated = graph.blocks["refine"].last_result.outputs
        assert isolated["info"]["execution_mode"] == "isolated"
        assert isolated["info"]["worker_threads"] == 2
        np.testing.assert_allclose(isolated["transform"], fitted["transform"], atol=1e-6)
        assert graph.blocks["after"].last_result.outputs["metrics"]["dice"] == pytest.approx(
            dice[2]
        )
        assert isolated["transform_record"]["direction"] == "fixed_to_moving"
    finally:
        graph.close()
