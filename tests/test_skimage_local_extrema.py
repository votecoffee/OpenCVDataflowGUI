"""Local plateau connectivity, border policy, coordinates, and saved graph replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

morphology = pytest.importorskip("skimage.morphology")
PROJECT = (
    Path(__file__).resolve().parents[1] / "examples/skimage tools/local_extrema/local_extrema.json"
)


def block(kind, **parameters):
    return builtin_registry().create(f"skimage.local_{kind}", parameters=parameters)


@pytest.mark.parametrize("kind,sign", [("maxima", 1), ("minima", -1)])
def test_connectivity_and_border_policy_match_native(kind, sign):
    values = np.zeros((12, 16), dtype=np.int16)
    values[3:5, 3:6] = 15 * sign
    values[5:7, 6:9] = 12 * sign
    values[:2, 11:14] = 19 * sign
    operator = getattr(morphology, f"local_{kind}")
    for connectivity, rank, allow_borders, count in (
        ("4", 1, True, 18),
        ("4", 1, False, 12),
        ("8", 2, True, 12),
        ("8", 2, False, 6),
    ):
        tool = block(kind, connectivity=connectivity, allow_borders=allow_borders)
        result = tool.execute({"image": values})
        assert result is not None, tool.error
        expected = operator(values, connectivity=rank, allow_borders=allow_borders)
        np.testing.assert_array_equal(result.outputs["mask"] != 0, expected)
        assert result.outputs["pixel_count"] == count
        assert result.outputs["points"] is NO_VALUE
        np.testing.assert_array_equal(result.outputs["image"], values)
        assert result.outputs["image"].dtype == np.int16


@pytest.mark.parametrize("kind,sign", [("maxima", 1), ("minima", -1)])
def test_custom_horizontal_footprint_changes_neighborhood(kind, sign):
    values = np.zeros((10, 13), dtype=np.float64)
    values[3, 3:8] = 2.4 * sign
    values[4, 3:8] = 1.3 * sign
    cells = [[0, 0, 0], [1, 1, 1], [0, 0, 0]]
    tool = block(kind, connectivity="footprint", shape="custom", custom_kernel=cells)
    result = tool.execute({"image": values})
    assert result is not None, tool.error
    operator = getattr(morphology, f"local_{kind}")
    expected = operator(values, footprint=np.array(cells, dtype=bool))
    np.testing.assert_array_equal(result.outputs["mask"] != 0, expected)
    assert result.outputs["pixel_count"] == 10
    same_grid = block(kind, connectivity="4")
    result = same_grid.execute({"image": values})
    assert result is not None, same_grid.error
    assert result.outputs["pixel_count"] == 5


def test_points_follow_output_selection_and_preserve_grid_and_ticket(monkeypatch):
    values = np.zeros((11, 17), dtype=np.uint16)
    values[3:5, 4:8] = 10
    values[7:9, 8:12] = 13
    scope = np.zeros(values.shape, dtype=np.uint8)
    scope[4, 6:8] = 255
    scope[7:9, 9] = 255
    spatial = frame([17, 11], "camera")
    clock = TicketClock()
    ticket = clock.issue("camera")
    payload = {"spatial": spatial, "ticket": ticket}
    inputs = {"image": ValuePacket(values, payload), "mask": ValuePacket(scope, payload)}
    tool = block("maxima", emit_points=True)
    result = tool.execute(inputs)
    assert result is not None, tool.error
    assert result.outputs["points"] == [[6, 4], [7, 4], [9, 7], [9, 8]]
    assert result.outputs["pixel_count"] == 4
    assert result.payloads["points"]["spatial"] == spatial
    assert result.payloads["points"]["ticket"] == ticket
    monkeypatch.setattr("opencv_dataflow.skimage_morphology._MAX_EXTREMA_POINTS", 3)
    assert tool.execute(inputs) is None
    assert "coordinate limit" in tool.error


def test_thin_images_flat_plateaus_and_invalid_kernels():
    line = np.array([[3, 2, 4]], dtype=np.uint8)
    tool = block("maxima", allow_borders=False)
    result = tool.execute({"image": line})
    assert result is not None, tool.error
    assert result.outputs["pixel_count"] == 0
    tool = block("maxima")
    result = tool.execute({"image": line})
    assert result is not None, tool.error
    np.testing.assert_array_equal(result.outputs["mask"], [[255, 0, 255]])
    flat = np.ones((6, 9), dtype=np.uint16)
    for kind in ("maxima", "minima"):
        tool = block(kind, emit_points=True)
        result = tool.execute({"image": flat})
        assert result is not None, tool.error
        assert result.outputs["points"] == []
        assert result.outputs["pixel_count"] == 0
    for parameters, message in (
        (dict(kernel=5), "3 × 3"),
        (dict(shape="custom", custom_kernel=[[0, 0, 0], [1, 1, 0], [0, 0, 0]]), "symmetric"),
        (dict(shape="custom", custom_kernel=[[0, 0, 0], [0, 1, 0], [0, 0, 0]]), "active neighbor"),
    ):
        invalid = block("maxima", connectivity="footprint", **parameters)
        assert invalid.execute({"image": flat}) is None
        assert message in invalid.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_graph_bright_and_dark_plateau_counts(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        for kind in ("maxima", "minima"):
            includes = graph.blocks[f"{kind}_include"].last_result
            excludes = graph.blocks[f"{kind}_interior"].last_result
            y = 10 if kind == "maxima" else 46
            assert includes.outputs["pixel_count"] == len(includes.outputs["points"]) == 66
            assert excludes.outputs["pixel_count"] == len(excludes.outputs["points"]) == 24
            assert np.all(excludes.outputs["mask"][y : y + 4, 14:20] == 255)
            assert not np.any(excludes.outputs["mask"][[0, -1]])
            assert bool(includes.drawings) == (profile == "debug")
    finally:
        graph.close()
