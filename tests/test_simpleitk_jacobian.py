"""Verify physical Jacobians, mask judgments and the saved diagnostic graph."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/jacobian_diagnostics"


@pytest.mark.parametrize("dimension", [2, 3])
def test_physical_jacobian_matches_known_affine_on_reflected_grid(dimension):
    angle = 0.64
    c, s = np.cos(angle), np.sin(angle)
    direction = np.array([[c, s, 0], [s, -c, 0], [0, 0, 1]])[:dimension, :dimension]
    spacing = np.array([0.8, 1.7, 2.2])[:dimension]
    origin = np.array([4.2, -1.5, 8.0])[:dimension]
    linear = np.array([[-0.4, 0.35, 0.12], [0.1, 0.18, 0.09], [-0.07, 0.11, -0.05]])[
        :dimension, :dimension
    ]
    size = (14, 11, 7)[:dimension]
    indices = np.moveaxis(np.indices(tuple(reversed(size)), dtype=float)[::-1], 0, -1)
    physical = (indices * spacing) @ direction.T + origin
    native = sitk.GetImageFromArray(physical @ linear.T + 2.0, isVector=True)
    native.SetSpacing(spacing)
    native.SetOrigin(origin)
    native.SetDirection(direction.ravel())
    block = builtin_registry().create("sitk.displacement_quality")
    result = block.execute({"displacement": MedicalImage(native)})
    assert block.state == "pass", block.error
    jacobian = result.outputs["jacobian"].image
    assert same_geometry(jacobian, native, tolerance=0)
    expected = np.linalg.det(np.eye(dimension) + linear)
    np.testing.assert_allclose(sitk.GetArrayFromImage(jacobian), expected, atol=1e-10)
    info = result.outputs["info"]
    assert info["fold_voxels"] == info["out_of_range_voxels"] == 0
    assert info["p05"] == pytest.approx(expected)
    assert info["p95"] == pytest.approx(expected)


def test_jacobian_reports_folds_and_range_violations_inside_a_ticketed_mask():
    _, x = np.indices((8, 20), dtype=np.float64)
    u = -1.4 * np.minimum(x, 7) + 0.3 * np.maximum(x - 7, 0)
    field = MedicalImage(
        sitk.GetImageFromArray(np.stack((u, np.zeros_like(u)), axis=-1), isVector=True)
    )
    left = (x >= 1) & (x <= 3)
    right = (x >= 14) & (x <= 16)
    mask = MedicalImage(sitk.GetImageFromArray((left | right).astype(np.uint8)))
    clock = TicketClock()
    current = clock.issue("source", "fixed", "current")
    stale = clock.issue("source", "fixed", "stale")
    block = builtin_registry().create(
        "sitk.displacement_quality", parameters={"maximum_determinant": 1.2}
    )
    inputs = {
        "displacement": ValuePacket(field, {"ticket": current}),
        "mask": ValuePacket(mask, {"ticket": current}),
    }
    result = block.execute(inputs)
    assert block.state == "fail" and result is not None
    assert {item["code"] for item in result.fail_reasons} == {
        "nonpositive_jacobian",
        "jacobian_range",
    }
    info = result.outputs["info"]
    assert info["selected_voxels"] == 48
    assert info["fold_voxels"] == info["out_of_range_voxels"] == 24
    assert info["fold_fraction"] == info["out_of_range_fraction"] == 0.5
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["fold_mask"].image), left)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["range_mask"].image), right)
    assert result.payloads["jacobian"]["ticket"]["value"] == "current"
    inputs["mask"] = ValuePacket(mask, {"ticket": stale})
    assert block.execute(inputs) is None
    assert "have different tickets" in block.error
    assert not block.current_emissions


def test_jacobian_mri_example_replays_mask_overlays_after_save_as(tmp_path):
    registry = builtin_registry()
    saved = tmp_path / "jacobian.json"
    original = Graph.load(_EXAMPLE / "hippocampus_001.json", registry)
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        info = graph.blocks["quality"].last_result.outputs["info"]
        assert info["fold_voxels"] == 0
        assert info["out_of_range_voxels"] == 8862
        assert info["minimum"] == pytest.approx(0.730673, abs=1e-6)
        assert info["maximum"] == pytest.approx(1.281285, abs=1e-6)
        for name in ("determinant_view", "context_view"):
            overlay = graph.blocks[name].last_result.outputs["mask"]
            assert np.asarray(overlay).shape == (51, 35)
            assert np.count_nonzero(overlay) == 552
    finally:
        graph.close()
