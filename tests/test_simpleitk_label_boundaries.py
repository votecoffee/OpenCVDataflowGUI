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


def test_saved_mri_matches_known_translation_and_preserves_label_sizes(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    project = Graph.load(root / "label_boundaries/hippocampus_001.json", registry)
    copy = tmp_path / "boundary-review.json"
    try:
        project.save(copy)
    finally:
        project.close()
    graph = Graph.load(copy, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        result = graph.blocks["compare"].last_result
        report = result.outputs["measurements"]
        assert [r["predicted_count"] for r in report["items"]] == [1324, 1624]
        for row in report["items"]:
            assert row["distances"]["hausdorff"] == pytest.approx(2)
            assert row["signed_physical_size_error"] == 0
            assert 0 < row["dice"] < 1
        original = graph.blocks["original"].last_result.outputs["mask"]
        shifted = graph.blocks["shifted"].last_result.outputs["mask"]
        assert np.any(original != shifted)
        assert result.payloads["measurements"]["ticket"]["value"] == "hippocampus_001"
    finally:
        graph.close()
