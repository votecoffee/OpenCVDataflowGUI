"""Check the native fit, bounded support, grid contracts and remap replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.remap_maps import COORDINATE_MAP_TAG
from opencv_dataflow.tickets import TicketClock

transform = pytest.importorskip("skimage.transform")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/piecewise_affine/piecewise_affine.json"
)
SOURCE = [[4, 4], [84, 4], [84, 68], [4, 68], [55, 38]]
TARGET = [[12, 10], [92, 10], [92, 74], [12, 74], [52, 42]]


def _block(**parameters):
    return builtin_registry().create("skimage.piecewise_affine", parameters=parameters)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_example_matches_barycentric_ground_truth_and_replays_exact_pixels(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        fit = graph.blocks["fit"].last_result
        replay = graph.blocks["replay"].last_result
        warped = fit.outputs["image"]
        assert warped.dtype == np.uint16 and warped.shape == (86, 106)
        assert fit.outputs["report"]["triangle_count"] == 4
        assert fit.outputs["report"]["control_error"]["max_pixels"] < 1e-9
        valid = np.zeros(warped.shape, dtype=bool)
        valid[10:75, 12:93] = True
        np.testing.assert_array_equal(fit.outputs["valid_mask"], valid * 255)
        assert fit.outputs["report"]["valid_pixels"] == 5265
        np.testing.assert_array_equal(warped[~valid], 2000)
        np.testing.assert_array_equal(warped, replay.outputs["image"])
        for key in ("spatial", "ticket"):
            assert fit.payloads["image"][key] == replay.payloads["image"][key]
        assert bool(fit.drawings) == (profile == "debug")

        # Halfway from the top edge midpoint to the center control.
        assert fit.outputs["map_x"][26, 52] == pytest.approx(49.5)
        assert fit.outputs["map_y"][26, 52] == pytest.approx(21)
        assert fit.outputs["map_x"][42, 52] == pytest.approx(55)
        assert fit.outputs["map_y"][42, 52] == pytest.approx(38)
        source_spatial = graph.blocks["panel"].last_result.payloads["image"]["spatial"]
        for axis in ("x", "y"):
            tag = fit.payloads[f"map_{axis}"][COORDINATE_MAP_TAG]
            assert tag["source_spatial"] == source_spatial
            assert tag["output_spatial"] == fit.payloads["valid_mask"]["spatial"]
            assert tag["id"] == fit.outputs["report"]["map_id"]
    finally:
        graph.close()


def test_wired_points_use_target_frame_and_native_pull_for_all_supported_centers():
    block = _block(interpolation="nearest")
    source = np.arange(76 * 92, dtype=np.uint16).reshape(76, 92)
    reference = np.zeros((86, 106), dtype=np.uint8)
    source_frame = frame([92, 76], "source")
    target_frame = frame([106, 86], "target")
    ticket = TicketClock().issue("source")
    inputs = {
        "image": ValuePacket(source, {"spatial": source_frame, "ticket": ticket}),
        "target": ValuePacket(reference, {"spatial": target_frame}),
        "source_points": ValuePacket(SOURCE, {"spatial": source_frame}),
        "target_points": ValuePacket(TARGET, {"spatial": target_frame}),
    }
    result = block.execute(inputs)
    assert result is not None and result.passed, block.error
    assert result.payloads["image"]["ticket"] == ticket
    assert result.payloads["image"]["spatial"] == target_frame
    valid = result.outputs["valid_mask"] != 0
    y, x = np.nonzero(valid)
    native = transform.PiecewiseAffineTransform.from_estimate(TARGET, SOURCE)
    expected = native(np.column_stack((x, y)))
    for axis, name in enumerate(("map_x", "map_y")):
        np.testing.assert_allclose(
            result.outputs[name][valid], expected[:, axis], atol=4e-6, rtol=0
        )

    block.parameters["width"] = 110
    assert block.execute(inputs) is None
    assert "match the wired target grid" in block.error
    block.parameters["width"] = 0
    inputs["target_points"] = ValuePacket(TARGET, {"spatial": frame([106, 86], "other")})
    assert block.execute(inputs) is None
    assert "corresponding image grid" in block.error


def test_mesh_validation_and_low_coverage_return_distinct_outcomes():
    source = np.zeros((76, 92), np.uint8)
    block = _block(source_points=SOURCE, target_points=TARGET, width=106, height=86)
    block.parameters["minimum_valid_fraction"] = 0.75
    result = block.execute({"image": source})
    assert result is not None and not result.passed
    assert result.fail_reasons[0]["code"] == "piecewise_affine.coverage"
    assert 0.5 < result.score < 0.75

    failed = block.execute({"image": source, "source_points": SOURCE[:-1] + [[90, 38]]})
    assert failed is None
    assert "mixed orientations" in block.error
    line = [[10, 7], [20, 7], [30, 7]]
    failed = block.execute({"image": source, "source_points": line, "target_points": line})
    assert failed is None
    assert "span two dimensions" in block.error
