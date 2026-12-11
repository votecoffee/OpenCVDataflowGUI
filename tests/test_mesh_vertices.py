"""Mesh vertex conversion retains geometry, color and the coordinate contract."""

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.meshes import TriangleMesh


@pytest.mark.parametrize("stored", [None, [[10, 20, 30], [40, 50, 60], [70, 80, 90]]])
def test_vertex_cloud_keeps_positions_order_units_frame_and_color(stored):
    mesh = TriangleMesh([[5, 0, 1], [-4, 3, 1], [2, -1, 2]],
                        [[1, 0, 2]], "mm", "fixture", colors=stored)
    block = builtin_registry().create("3d.mesh_vertices", parameters={"fallback_rgb": [255, 255, 0]})
    result = block.execute({"mesh": mesh})
    assert result is not None, block.error
    assert result.outputs["count"] == 3
    assert (result.outputs["cloud"].units, result.outputs["cloud"].frame) == ("mm", "fixture")
    np.testing.assert_array_equal(result.outputs["cloud"].points, mesh.vertices)
    np.testing.assert_array_equal(result.outputs["cloud"].colors,
                                  [[255, 255, 0]] * 3 if stored is None else stored)


def test_vertex_fallback_must_be_three_rgb_bytes():
    block = builtin_registry().create("3d.mesh_vertices", parameters={"fallback_rgb": [256, 0, 0]})
    mesh = TriangleMesh([[0, 0, 0], [0, 1, 0], [1, 0, 0]], [[0, 1, 2]])
    assert block.execute({"mesh": mesh}) is None
    assert "RGB bytes" in block.error
    assert not block.current_emissions
