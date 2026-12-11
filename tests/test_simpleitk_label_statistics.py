"""Independent shape, intensity, selection and saved MRI checks."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage
from opencv_dataflow.tickets import TicketClock, ticket_key

sitk = pytest.importorskip("SimpleITK")


def measure(**parameters):
    return builtin_registry().create("sitk.label_statistics", parameters=parameters)


def test_calibrated_shape_axes_box_and_sample_intensity():
    labels = np.zeros((6, 8, 10), np.uint16)
    labels[1:5, 2:5, 2:7] = 11
    z, y, x = np.indices(labels.shape)
    intensity = (x + 10 * y + 100 * z).astype(np.uint16)
    native = sitk.GetImageFromArray(labels)
    origin, spacing = np.array([8, -10, 6]), np.array([0.6, 1.1, 2.2])
    direction = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    native.SetSpacing(spacing.tolist())
    native.SetOrigin(origin.tolist())
    native.SetDirection(direction.ravel().tolist())
    levels = sitk.GetImageFromArray(intensity)
    levels.CopyInformation(native)
    block = measure(compute_oriented_box=True, length_unit="mm")
    result = block.execute({"labels": MedicalImage(native), "intensity": MedicalImage(levels)})
    assert block.state == "pass", block.error
    report = result.outputs["measurements"]
    assert report["length_unit"] == "mm"
    assert result.outputs["count"] == 1
    row = report["items"][0]
    assert row["id"] == 11
    g, metrics = row["geometry"], row["metrics"]
    assert g["bbox_start_index_xyz"] == [2, 2, 1]
    assert g["bbox_size_xyz"] == [5, 3, 4]
    assert metrics["sample_count"] == 60
    assert metrics["physical_size"] == pytest.approx(60 * np.prod(spacing))
    assert metrics["samples_on_image_border"] == 0
    assert metrics["surface_area_estimate"] > 0
    selected = labels == 11
    indices = np.argwhere(selected)[:, ::-1]
    physical = origin + (indices * spacing) @ direction.T
    np.testing.assert_allclose(g["centroid_physical_xyz"], physical.mean(axis=0))
    np.testing.assert_allclose(g["centroid_index_xyz"], indices.mean(axis=0))
    axes = np.array(g["principal_axes_xyz"])
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-10)
    cov = axes.T @ np.diag(g["principal_moments"]) @ axes
    np.testing.assert_allclose(cov, np.cov(physical.T, bias=True), atol=1e-10)
    box = g["oriented_box"]
    assert len(box["vertices_xyz"]) == 8
    np.testing.assert_allclose(sorted(box["side_lengths"]), sorted(spacing * [5, 3, 4]))

    samples = intensity[selected]
    stats = row["intensity"]
    assert stats["minimum"] == samples.min()
    assert stats["maximum"] == samples.max()
    assert stats["sum"] == samples.sum()
    assert stats["mean"] == pytest.approx(samples.mean())
    assert stats["sample_variance"] == pytest.approx(samples.var(ddof=1))
    assert stats["sample_standard_deviation"] == pytest.approx(samples.std(ddof=1))
    assert samples.min() <= stats["histogram_median"] <= samples.max()
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["labels"].image), labels)


def test_masks_exclude_sparse_unsigned_label_and_report_it_missing():
    first, second = 2**63 + 50, 2**64 - 1
    array = np.array([[0, first, 0], [0, first, second]], np.uint64)
    labels = MedicalImage(sitk.GetImageFromArray(array))
    mask = MedicalImage(sitk.GetImageFromArray(np.array([[0, 1, 0], [0, 1, 0]], np.uint8)))
    block = measure(label_ids=[second, first], compute_perimeter=False)
    result = block.execute({"labels": labels, "mask": mask})
    assert block.state == "fail"
    report = result.outputs["measurements"]
    assert report["missing_label_ids"] == [second]
    assert report["items"][0]["id"] == first
    assert report["items"][0]["metrics"] == {
        "sample_count": 2,
        "physical_size": 2.0,
        "samples_on_image_border": 2,
    }
    assert result.outputs["centroids"]["points_xyz"] == [[1.0, 0.5]]
    assert result.fail_reasons[0]["code"] == "missing_medical_labels"
    unmasked = measure().execute({"labels": labels})
    assert unmasked.outputs["centroids"]["label_ids"] == [first, second]
    assert all(
        "perimeter_estimate" in v["metrics"] for v in unmasked.outputs["measurements"]["items"]
    )


def test_rejects_unregistered_inputs_and_unbounded_label_discovery():
    source = sitk.GetImageFromArray(np.ones((3, 6), np.uint8))
    shifted = sitk.GetImageFromArray(np.zeros((3, 6), np.uint8))
    shifted.SetOrigin((0.01, 0))
    block = measure()
    assert (
        block.execute({"labels": MedicalImage(source), "intensity": MedicalImage(shifted)}) is None
    )
    assert "exact label grid" in block.error

    many = MedicalImage(sitk.GetImageFromArray(np.arange(1, 514, dtype=np.uint16)[None, :]))
    assert block.execute({"labels": many}) is None
    assert "at most 512 label IDs" in block.error
    result = measure(label_ids=[513]).execute({"labels": many})
    assert result.outputs["centroids"]["label_ids"] == [513]


def test_ticket_alignment_can_be_explicitly_relaxed_for_a_registered_reference():
    image = MedicalImage(sitk.GetImageFromArray(np.ones((5, 6), np.uint8)))
    clock = TicketClock()
    a = clock.issue("labels", "fixed", "current")
    b = clock.issue("reference", "fixed", "reference")
    inputs = {
        "labels": ValuePacket(image, {"ticket": a}),
        "intensity": ValuePacket(image, {"ticket": b}),
    }
    block = measure()
    assert block.execute(inputs) is None
    assert "different tickets" in block.error
    result = measure(input_alignment="physical_grid").execute(inputs)
    assert result.payloads["measurements"]["ticket"]["value"] == "current"


def test_mri_expert_labels_match_array_and_drive_review_after_save_as(tmp_path):
    project_dir = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    path = project_dir / "label_statistics/hippocampus_001.json"
    registry = builtin_registry()
    graph = Graph.load(path, registry)
    saved = tmp_path / "label-study.json"
    try:
        graph.save(saved)
    finally:
        graph.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.set_run_profile("balanced")
        graph.filmstrip_enabled = True
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        native = graph.blocks["labels"].last_result.outputs["image"].image
        levels = graph.blocks["mri"].last_result.outputs["image"].image
        values, intensities = (sitk.GetArrayFromImage(item) for item in (native, levels))
        result = graph.blocks["measure"].last_result
        report = result.outputs["measurements"]
        assert [row["id"] for row in report["items"]] == [1, 2]
        for row in report["items"]:
            selected = values == row["id"]
            index = np.argwhere(selected)[:, ::-1].mean(axis=0)
            expected = np.array([-1, -1, 1]) + np.array([-1, -1, 1]) * index
            assert row["metrics"]["sample_count"] == int(selected.sum())
            assert row["intensity"]["mean"] == pytest.approx(intensities[selected].mean())
            np.testing.assert_allclose(row["geometry"]["centroid_physical_xyz"], expected)
        assert report["length_unit"] == "mm"
        for selection, review, ident in (("one", "view", 1), ("two", "view_two", 2)):
            point = graph.blocks[selection].last_result.outputs["centroids"]
            assert point["label_ids"] == [ident]
            view = graph.blocks[review].last_result
            assert view.outputs["plane"]["center_xyz"] == point["points_xyz"][0]
            assert np.any(view.outputs["mask"])
            (marker,) = view.drawings["Physical landmarks"].objects
            np.testing.assert_allclose(marker.points[0], [48, 48])
        ticket = result.payloads["measurements"]["ticket"]
        assert ticket["value"] == "hippocampus_001"
        (row,) = graph.filmstrip.snapshot()
        assert ticket_key(row["ticket"]) == ticket_key(ticket) and row["override"].detail
        compare = graph.blocks["comparison"].last_result.outputs["image"]
        assert compare.shape == (97, 198, 3)
        assert compare[48, 48].tolist() == [255, 230, 80]
        assert compare[48, 149].tolist() == [255, 230, 80]
    finally:
        graph.close()
