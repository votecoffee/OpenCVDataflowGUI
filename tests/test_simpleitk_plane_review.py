"""Check physical sampling, display controls and label overlays on medical planes."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simpleitk_image import MedicalImage

sitk = pytest.importorskip("SimpleITK")


def review(**parameters):
    return builtin_registry().create("sitk.review_plane", parameters=parameters)


def test_oblique_plane_samples_an_anisotropic_affine_ramp():
    z, y, x = np.indices((13, 15, 17))
    native = sitk.GetImageFromArray((2 * x + 4 * y + 6 * z).astype(np.float32))
    direction = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    origin, spacing = np.array([3, 8, -2]), np.array([0.7, 1.3, 3.5])
    native.SetDirection(direction.flatten().tolist())
    native.SetOrigin(origin.tolist())
    native.SetSpacing(spacing.tolist())
    center = origin + direction @ (spacing * [8.25, 7.1, 5.2])
    axes = [[0.8, 0.6, 0], [-0.36, 0.48, 0.8]]
    block = review(
        orientation="oblique",
        oblique_axes=axes,
        width=6,
        height=7,
        pixel_spacing=0.8,
        center_xyz=center.tolist(),
    )
    result = block.execute({"image": MedicalImage(native)})
    assert block.state == "pass", block.error
    plane = result.outputs["plane"]
    v, u = np.indices((7, 6))
    points = center + (u - 2.5)[..., None] * np.array(axes[0]) * 0.8
    points += (v - 3)[..., None] * np.array(axes[1]) * 0.8
    indices = ((points - origin) @ direction) / spacing
    np.testing.assert_allclose(result.outputs["image"], indices @ [2, 4, 6], atol=1e-10)
    np.testing.assert_allclose(plane["origin_xyz"], points[0, 0])
    reconstructed = (
        np.array(plane["origin_xyz"])
        + u[..., None] * np.array(plane["column_step_xyz"])
        + v[..., None] * np.array(plane["row_step_xyz"])
    )
    np.testing.assert_allclose(reconstructed, points, atol=1e-12)
    assert result.outputs["mask"] is NO_VALUE
    assert result.outputs["image"].dtype == np.float64
    assert result.outputs["preview"].shape == (7, 6, 3)
    assert result.payloads["image"]["medical_review_plane"] == plane


def test_manual_window_and_nearest_label_overlay_preserve_raw_plane():
    values = np.full((5, 5, 5), 20, np.uint16)
    label_values = np.zeros_like(values)
    label_values[2, 2, 1] = 17
    label_values[2, 2, 2] = 18
    volume = MedicalImage(sitk.GetImageFromArray(values))
    labels = MedicalImage(sitk.GetImageFromArray(label_values))
    block = review(
        width=3,
        height=3,
        center_xyz=[2, 2, 2],
        label=17,
        label_opacity=1,
        window="manual",
        window_lower=0,
        window_upper=40,
    )
    result = block.execute({"image": volume, "labels": labels})
    assert block.state == "pass", block.error
    expected = np.zeros((3, 3), np.uint8)
    expected[1, 0] = 255
    np.testing.assert_array_equal(result.outputs["mask"], expected)
    assert np.all(result.outputs["image"] == 20)
    assert result.outputs["preview"][1, 0].tolist() == [32, 180, 255]
    assert result.outputs["preview"][1, 1].tolist() == [128, 128, 128]
    frames = [result.payloads[name]["spatial"] for name in ("image", "preview", "mask")]
    assert all(value == frames[0] for value in frames)

    # A changed physical plane must not inherit the old frame's pixel coordinates.
    moved = block.execute({"image": volume, "center": [[2, 2, 3]]})
    assert moved.payloads["image"]["spatial"]["root_id"] != frames[0]["root_id"]


def test_rejects_unregistered_label_grid_and_invalid_plane_settings():
    volume = MedicalImage(sitk.Image(5, 5, 5, sitk.sitkUInt8))
    label_native = sitk.Image(5, 5, 5, sitk.sitkUInt8)
    label_native.SetOrigin((1, 0, 0))
    labels = MedicalImage(label_native)
    block = review(width=3, height=3)
    assert block.execute({"image": volume, "labels": labels}) is None
    assert "physical grid" in block.error
    probe = review(orientation="oblique", oblique_axes=[[1, 0, 0], [2, 0, 0]])
    assert probe.execute({"image": volume}) is None
    assert "perpendicular" in probe.error
    assert block.execute({"image": volume, "center": [[5, 2, 2]]}) is None
    assert "inside the volume" in block.error


def test_saved_mri_project_shares_anchor_and_label_across_four_planes(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    graph = Graph.load(root / "plane_review/hippocampus_001.json", registry)
    path = tmp_path / "mri-planes.json"
    try:
        graph.save(path)
    finally:
        graph.close()
    graph = Graph.load(path, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.set_run_profile("balanced")
        graph.filmstrip_enabled = True
        graph.run()
        ids = set()
        for name in ("xy", "xz", "yz", "oblique"):
            block = graph.blocks[name]
            assert block.state == "pass", block.error
            result = block.last_result
            assert result.outputs["plane"]["center_xyz"] == [-19, -38, 12]
            assert set(np.unique(result.outputs["mask"])) == {0, 255}
            assert result.outputs["mask"][48, 48] == 255
            assert result.outputs["preview"].shape == (97, 97, 3)
            assert result.payloads["image"]["ticket"]["value"] == "hippocampus_001"
            ids.add(result.payloads["image"]["spatial"]["root_id"])
        assert len(ids) == 4
        comparison = graph.blocks["comparison"].last_result
        joined = comparison.outputs["image"]
        assert joined.shape == (198, 198, 3)
        for name, left, top in (
            ("xy", 0, 0),
            ("xz", 101, 0),
            ("yz", 0, 101),
            ("oblique", 101, 101),
        ):
            expected = graph.blocks[name].last_result.outputs["preview"]
            np.testing.assert_array_equal(joined[top : top + 97, left : left + 97], expected)
        (row,) = graph.filmstrip.snapshot()
        assert row["override"].detail
        assert row["ticket"] == comparison.payloads["image"]["ticket"]
    finally:
        graph.close()
