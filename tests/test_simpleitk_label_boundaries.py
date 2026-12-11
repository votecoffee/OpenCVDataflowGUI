"""Numerical and saved-project checks for calibrated boundary comparison."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage

sitk = pytest.importorskip("SimpleITK")


def comparison(**parameters):
    return builtin_registry().create("sitk.label_boundaries", parameters=parameters)


def _faces(mask):
    height, width = mask.shape
    return np.array(
        [
            [y, x]
            for y, x in zip(*np.nonzero(mask), strict=True)
            if any(
                not (0 <= r < height and 0 <= c < width) or not mask[r, c]
                for r, c in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1))
            )
        ]
    )


def test_boundary_distances_match_brute_force_on_anisotropic_grid():
    predicted, reference = np.zeros((7, 9), np.uint8), np.zeros((7, 9), np.uint8)
    reference[:3, :3] = 4
    predicted[:3, 2:5] = 4
    predicted[5, 7] = 4
    a, b = (sitk.GetImageFromArray(image) for image in (predicted, reference))
    a.SetOrigin((20, 4))
    a.SetSpacing((0.75, 2.0))
    a.SetDirection((0.0, -1.0, 1.0, 0.0))
    b.CopyInformation(a)
    block = comparison(
        percentile=80, boundary_tolerance=0.8, judge_distance="percentile", maximum_distance=0.1
    )
    result = block.execute({"image": MedicalImage(a), "reference": MedicalImage(b)})
    assert block.state == "fail"
    assert result.fail_reasons[0]["code"] == "boundary_distance_exceeded"
    report = result.outputs["measurements"]
    assert report["over_limit_label_ids"] == [4]
    row = report["items"][0]
    assert row["overlap_count"] == 3
    assert row["dice"] == pytest.approx(6 / 19)
    assert row["jaccard"] == pytest.approx(3 / 16)
    assert row["signed_physical_size_error"] == 1.5
    assert row["absolute_physical_size_error"] == 1.5
    assert row["relative_physical_size_error"] == pytest.approx(1 / 9)
    p = _faces(predicted == 4) * [2.0, 0.75]
    r = _faces(reference == 4) * [2.0, 0.75]
    pair_distances = np.linalg.norm(p[:, None, :] - r[None, :, :], axis=2)
    distances = row["distances"]
    toward_r, toward_p = pair_distances.min(axis=1), pair_distances.min(axis=0)
    for direction, actual in (
        ("prediction_to_reference", toward_r),
        ("reference_to_prediction", toward_p),
    ):
        stats = distances[direction]
        assert stats["mean"] == pytest.approx(actual.mean())
        assert stats["max"] == pytest.approx(actual.max())
        assert stats["percentile"] == pytest.approx(np.percentile(actual, 80))
    together = np.r_[toward_r, toward_p]
    assert distances["hausdorff"] == pytest.approx(together.max())
    assert distances["mean_surface_distance"] == pytest.approx(together.mean())
    assert distances["boundary_dice_at_tolerance"] == pytest.approx(np.mean(together <= 0.8))
    assert distances["hausdorff_at_percentile"] == pytest.approx(
        max(np.percentile(toward_r, 80), np.percentile(toward_p, 80))
    )


@pytest.mark.parametrize("connectivity,count", [("face", 4), ("full", 5)])
def test_connected_neighborhood_defines_boundary_points(connectivity, count):
    image = MedicalImage(
        sitk.GetImageFromArray(np.array([[0, 6, 0], [6, 6, 6], [0, 6, 0]], np.uint8))
    )
    block = comparison(connectivity=connectivity, boundary_tolerance=0, judge_distance="hausdorff")
    result = block.execute({"image": image, "reference": image})
    assert block.state == "pass", block.error
    stats = result.outputs["measurements"]["items"][0]["distances"]
    assert stats["prediction_to_reference"]["count"] == count
    assert stats["hausdorff"] == stats["hausdorff_at_percentile"] == 0
    assert stats["boundary_dice_at_tolerance"] == 1


def test_missing_after_mask_emits_counts_without_fabricating_distances():
    a, b, mask = (
        MedicalImage(sitk.GetImageFromArray(np.array([row], np.uint16)))
        for row in ([0, 1, 2, 3], [4, 1, 0, 0], [0, 1, 1, 0])
    )
    inputs = {"image": a, "reference": b, "mask": mask}
    for policy, state in (("fail", "fail"), ("report", "pass")):
        block = comparison(label_ids=[1, 2, 3], missing_policy=policy)
        result = block.execute(inputs)
        assert block.state == state, block.error
        rows = result.outputs["measurements"]["items"]
        assert [r["status"] for r in rows] == ["compared", "missing_reference", "both_absent"]
        assert rows[1]["dice"] == 0
        assert rows[1]["relative_physical_size_error"] is None
        assert rows[2]["dice"] is None
        assert rows[1]["distances"] is rows[2]["distances"] is None
        assert result.outputs["measurements"]["missing_label_ids"] == [2, 3]


def test_saved_annulus_distinguishes_foreground_and_boundary_hausdorff(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    filename = root / "boundary_evaluation_notebook/annulus_hausdorff.json"
    registry = builtin_registry()
    saved = tmp_path / filename.name
    graph = Graph.load(filename, registry)
    try:
        graph.save(saved)
    finally:
        graph.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        distance = graph.blocks["distance"]
        candidate = graph.blocks["candidate"].last_result.outputs["image"]
        reference = graph.blocks["reference"].last_result.outputs["image"]
        row = distance.last_result.outputs["measurements"]["items"][0]
        distances = row["distances"]
        hausdorff = sitk.HausdorffDistanceImageFilter()
        hausdorff.Execute(candidate.image, reference.image)
        assert distances["voxel_hausdorff"] == pytest.approx(hausdorff.GetHausdorffDistance())
        assert distances["voxel_hausdorff"] == 3.0
        assert distances["hausdorff"] == pytest.approx(np.sqrt(31.25))
        assert row["dice"] == pytest.approx(904 / 955)

        joined = graph.blocks["comparison"].last_result.outputs["image"]
        assert joined.shape == (33, 133)
        (filmstrip,) = graph.filmstrip.snapshot()
        assert filmstrip["state"] == "pass" and filmstrip["override"] is not None
        np.testing.assert_array_equal(
            joined[:, :65] != 0, sitk.GetArrayViewFromImage(reference.image)
        )
        np.testing.assert_array_equal(
            joined[:, 68:] != 0, sitk.GetArrayViewFromImage(candidate.image)
        )

        distance.parameters["include_voxel_hausdorff"] = False
        distance.parameters["judge_distance"] = "voxel_hausdorff"
        distance.parameters["maximum_distance"] = 4
        result = distance.execute({"image": candidate, "reference": reference})
        assert result.passed
        distance.parameters["judge_distance"] = "hausdorff"
        result = distance.execute({"image": candidate, "reference": reference})
        assert not result.passed
        assert result.fail_reasons[0]["code"] == "boundary_distance_exceeded"
        assert "voxel_hausdorff" not in result.outputs["measurements"]["items"][0]["distances"]
    finally:
        graph.close()


def test_saved_mri_matches_brute_force_surfaces_and_physical_volume(tmp_path):
    from scipy.ndimage import binary_erosion, generate_binary_structure
    from scipy.spatial.distance import cdist

    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    filename = root / "boundary_evaluation_notebook/mri_boundary_evaluation.json"
    registry = builtin_registry()
    saved = tmp_path / filename.name
    graph = Graph.load(filename, registry)
    try:
        graph.save(saved)
    finally:
        graph.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        truth = graph.blocks["truth"].last_result.outputs["image"].image
        structure = generate_binary_structure(3, 1)
        spacing = truth.GetSpacing()[::-1]
        expert = sitk.GetArrayViewFromImage(truth) == 1
        truth_points = np.argwhere(expert & ~binary_erosion(expert, structure=structure)) * spacing
        for block_id, upstream, overlap, size_error in (
            ("before", "front", 278, -1041),
            ("after", "contour", 825, -187),
        ):
            candidate = graph.blocks[upstream].last_result.outputs["image"].image
            selected = sitk.GetArrayViewFromImage(candidate) == 1
            predicted_points = (
                np.argwhere(selected & ~binary_erosion(selected, structure=structure)) * spacing
            )
            pairwise = cdist(predicted_points, truth_points)
            forward, reverse = pairwise.min(axis=1), pairwise.min(axis=0)
            pooled = np.concatenate((forward, reverse))
            result = graph.blocks[block_id].last_result.outputs["measurements"]["items"][0]
            distances = result["distances"]
            assert result["overlap_count"] == overlap
            assert result["signed_physical_size_error"] == size_error
            assert distances["hausdorff"] == pytest.approx(pooled.max())
            assert distances["hausdorff_at_percentile"] == pytest.approx(
                max(np.percentile(forward, 95), np.percentile(reverse, 95))
            )
            assert distances["mean_surface_distance"] == pytest.approx(pooled.mean())
            assert distances["median_surface_distance"] == pytest.approx(np.median(pooled))
            assert distances["std_surface_distance"] == pytest.approx(pooled.std())
    finally:
        graph.close()
