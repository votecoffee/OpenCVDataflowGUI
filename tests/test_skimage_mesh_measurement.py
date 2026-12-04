"""Verify calibrated marching cubes, border handling, and triangle area."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.meshes import TriangleMesh
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simpleitk_image import MedicalImage

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("skimage.measure")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/volume_mesh_surface_area/volume_mesh_surface_area.json"
)


def _extract(**parameters):
    return builtin_registry().create("skimage.mesh_from_volume_label", parameters=parameters)


def _signed_volume(mesh):
    xyz = mesh.vertices.astype(float)
    a, b, c = (xyz - xyz.mean(axis=0))[mesh.faces].transpose(1, 0, 2)
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6


def test_saved_example_matches_analytic_area_and_world_bounds():
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["source"].last_result
        sx, sy, sz = source.outputs["image"].image.GetSpacing()
        area = np.sqrt((sx * sy) ** 2 + (sx * sz) ** 2 + (sy * sz) ** 2)
        for key, ratio, faces, touches in (
            ("interior", 1.0, 8, False),
            ("padded", 1.0, 8, True),
            ("open", 0.5, 4, True),
        ):
            extracted = graph.blocks[key].last_result
            mesh = extracted.outputs["mesh"]
            result = graph.blocks[f"area_{key}"].last_result
            assert mesh.units == "mm" and mesh.frame == "example_volume"
            assert len(mesh.faces) == faces
            assert extracted.outputs["report"]["touches_volume_boundary"] is touches
            assert result.outputs["area"] == pytest.approx(ratio * area, rel=1e-12)
            assert extracted.payloads["mesh"]["ticket"] == source.payloads["image"]["ticket"]
            if faces == 8:
                assert _signed_volume(mesh) == pytest.approx(sx * sy * sz / 6)
        interior = graph.blocks["interior"].last_result.outputs["mesh"].vertices
        np.testing.assert_allclose(interior.min(axis=0), [3.25, -4.25, 35.0])
        np.testing.assert_allclose(interior.max(axis=0), [4.75, -3.75, 37.0])
    finally:
        graph.close()


def test_mask_selection_and_winding_with_reflected_physical_grid():
    values = np.zeros((5, 6, 7), np.uint8)
    values[2, 3, 4] = values[4, 3, 4] = 2
    image = sitk.GetImageFromArray(values)
    image.SetSpacing((0.5, 1.5, 2.0))
    image.SetDirection((-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    selected = np.ones_like(values)
    selected[4, :, :] = 0
    mask = sitk.GetImageFromArray(selected)
    mask.CopyInformation(image)
    block = _extract(label=2, method="lorensen", boundary="require_interior")
    inputs = {"labels": MedicalImage(image), "mask": MedicalImage(mask)}
    result = block.execute(inputs)
    assert result and result.passed, block.error
    mesh = result.outputs["mesh"]
    assert _signed_volume(mesh) == pytest.approx(0.25)
    assert result.outputs["report"]["foreground_voxels"] == 1
    mask.SetOrigin((0.0, 0.0, 1.0))
    assert block.execute(inputs) is None
    assert "share the physical grid" in block.error


def test_empty_or_boundary_rejected_labels_emit_a_report_without_a_mesh():
    inputs = {"labels": MedicalImage(sitk.GetImageFromArray(np.ones((1, 1, 1), np.uint8)))}
    for options, expected_reason in (
        ({"label": 2}, "label_not_found"),
        ({"boundary": "require_interior"}, "label_touches_volume_boundary"),
        ({"boundary": "open"}, "no_label_surface"),
    ):
        result = _extract(**options).execute(inputs)
        assert result and not result.passed
        assert any(reason["code"] == expected_reason for reason in result.fail_reasons)
        assert result.outputs["mesh"] is NO_VALUE
        assert result.outputs["report"]["face_count"] == 0
    padded = _extract().execute(inputs)
    assert padded and padded.passed and padded.outputs["report"]["face_count"] == 8


def test_area_accepts_a_tilted_open_mesh_and_enforces_triangle_budget():
    mesh = TriangleMesh(
        [[1, 2, 3], [5, 2, 3], [1, 5, 7], [5, 5, 7]],
        [[0, 1, 2], [2, 1, 3]],
        units="mm",
        frame="fixture",
    )
    block = builtin_registry().create("skimage.mesh_surface_area")
    result = block.execute({"mesh": mesh})
    assert result and result.passed, block.error
    assert result.outputs["area"] == pytest.approx(20.0)
    assert result.outputs["report"]["length_unit"] == "mm"
    block.parameters["max_faces"] = 1
    assert block.execute({"mesh": mesh}) is None
    assert "triangle budget" in block.error


@pytest.mark.parametrize("origin", [1e10, 2.0**100])
def test_unrepresentable_coordinates_and_triangle_limits_report_errors(origin):
    native = sitk.GetImageFromArray(np.ones((1, 1, 1), np.uint8))
    block = _extract(max_faces=4)
    assert block.execute({"labels": MedicalImage(native)}) is None
    assert "triangle budget" in block.error
    native.SetOrigin((origin, 0.0, 0.0))
    block.parameters["max_faces"] = 8
    assert block.execute({"labels": MedicalImage(native)}) is None
    assert "float32 precision" in block.error
