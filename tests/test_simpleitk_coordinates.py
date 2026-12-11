"""Physical coordinate transforms, frame checks, and real MRI replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage

sitk = pytest.importorskip("SimpleITK")


def block(direction, **parameters):
    return builtin_registry().create(f"sitk.{direction}", parameters=parameters)


def test_continuous_coordinates_respect_anisotropic_oblique_geometry():
    image = sitk.Image(7, 8, 9, sitk.sitkUInt8)
    direction = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    origin, spacing = [2, -7, 15], [0.5, 1.25, 3.5]
    image.SetDirection(direction.ravel().tolist())
    image.SetOrigin(origin)
    image.SetSpacing(spacing)
    reference = MedicalImage(image)
    points = [[0.25, 3.75, 4.125], [4.25, 0.5, 0]]
    forward = block("index_to_physical", rows=points)
    source = ValuePacket(reference, {"spatial": frame([7, 8], "old-plane"), "source_note": "MRI"})
    result = forward.execute({"image": source})
    assert result.payloads["coordinates"]["source_note"] == "MRI"
    assert "spatial" not in result.payloads["coordinates"]
    physical = result.outputs["coordinates"]
    assert physical["space"] == "physical"
    np.testing.assert_allclose(
        physical["points_xyz"], origin + (points * np.array(spacing)) @ direction.T
    )

    inverse = block("physical_to_index")
    result = inverse.execute({"image": reference, "coordinates": physical})
    indices = result.outputs["coordinates"]
    assert indices["space"] == "index"
    assert indices["grid"]["direction_xyz"] == direction.ravel().tolist()
    np.testing.assert_allclose(indices["points_xyz"], points, atol=1e-12)
    assert result.outputs["inside"] == [True, True]


def test_nearest_and_outside_use_voxel_extent_without_clamping():
    reference = MedicalImage(sitk.Image(4, 3, sitk.sitkUInt8))
    op = block("physical_to_index", index_mode="nearest", fail_if_outside=True)
    result = op.execute(
        {
            "image": reference,
            "coordinates": [[-0.5, 1.5], [3.5, 1.4], [0.49999999999999994, -1.5]],
        }
    )
    assert op.state == "fail"
    assert result.outputs["coordinates"]["points_xyz"] == [[0, 2], [4, 1], [0, -1]]
    assert result.outputs["inside"] == [True, False, False]
    assert result.outputs["inside_count"] == 1
    assert result.fail_reasons[0]["code"] == "outside_medical_grid"


def test_physically_named_frame_supports_distinct_grids_but_index_document_cannot_mix_them():
    native = sitk.Image(5, 7, sitk.sitkUInt8)
    first, second = MedicalImage(native), MedicalImage(sitk.Image(10, 14, sitk.sitkUInt8))
    second.image.SetSpacing([0.5, 0.5])
    forward = block("index_to_physical", frame_id="case-001", rows=[[2, 3]])
    physical = forward.execute({"image": first}).outputs["coordinates"]
    mismatch = block("physical_to_index")
    assert mismatch.execute({"image": second, "coordinates": physical}) is None
    assert "different physical frames" in mismatch.error

    inverse = block("physical_to_index", frame_id="case-001")
    converted = inverse.execute({"image": second, "coordinates": physical}).outputs["coordinates"]
    assert converted["points_xyz"] == [[4, 6]]
    assert forward.execute({"image": first, "coordinates": converted}) is None
    assert "different image grid" in forward.error
    assert forward.execute({"image": first, "coordinates": physical}) is None
    assert "Expected a SimpleITK index" in forward.error


@pytest.mark.parametrize(
    "rows,error",
    [
        ([[True, 1]], "finite XY"),
        ([[float("inf"), 1]], "not JSON compliant"),
        ([[0, 1, 2]], "dimension must match"),
    ],
)
def test_invalid_coordinates_do_not_emit(rows, error):
    reference = MedicalImage(sitk.Image(3, 4, sitk.sitkUInt8))
    op = block("index_to_physical")
    assert op.execute({"image": reference, "coordinates": rows}) is None
    assert error in op.error
    assert not op.current_emissions


def test_saved_real_mri_points_roundtrip_without_detaching_ticket(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    graph = Graph.load(root / "physical_coordinates/hippocampus_001.json", registry)
    path = tmp_path / "mri-points.json"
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
        assert all(b.state == "pass" for b in graph.processing_blocks())
        physical = graph.blocks["points"].last_result
        assert physical.outputs["coordinates"]["points_xyz"] == [
            [-1, -1, 1],
            [-18, -26, 18],
            [-18.5, -26.25, 18],
            [-36, -26, 18],
        ]
        for name in ("continuous", "nearest"):
            result = graph.blocks[name].last_result
            assert result.outputs["inside"] == [True, True, True, False]
            assert result.payloads["coordinates"]["ticket"]["value"] == "hippocampus_001"
        continuous = graph.blocks["continuous"].last_result.outputs["coordinates"]
        nearest = graph.blocks["nearest"].last_result.outputs["coordinates"]
        assert continuous["points_xyz"] == graph.blocks["points"].parameters["rows"]
        assert nearest["points_xyz"][2] == [18, 25, 17]

        ticket = physical.payloads["coordinates"]["ticket"]
        plane = graph.blocks["plane"].last_result
        markers = plane.drawings["Physical landmarks"].objects
        np.testing.assert_allclose(
            [marker.points[0] for marker in markers],
            [[174.5, 254.5], [179.5, 257.0]],
        )
        preview = plane.outputs["preview"]
        overlay = graph.blocks["overlay"].last_result
        assert overlay.payloads["image"]["ticket"] == ticket
        rendered = overlay.outputs["image"]
        assert rendered.shape == preview.shape == (510, 350, 3)
        changed_y, changed_x = np.where(np.any(rendered != preview, axis=2))
        assert len(changed_x) > 0
        assert 165 <= changed_x.min() < changed_x.max() <= 190
        assert 245 <= changed_y.min() < changed_y.max() <= 270
        rows = graph.filmstrip.snapshot()
        assert len(rows) == 1 and rows[0]["ticket"] == ticket
        assert rows[0]["override"].detail

        graph.blocks["points"].parameters["fail_if_outside"] = True
        graph.run()
        forward = graph.blocks["points"]
        assert forward.state == "fail"
        assert forward.last_result.outputs["inside"] == [True, True, True, False]
        assert forward.last_result.fail_reasons[0]["code"] == "outside_medical_grid"
        assert forward.current_emissions["coordinates"]
    finally:
        graph.close()
