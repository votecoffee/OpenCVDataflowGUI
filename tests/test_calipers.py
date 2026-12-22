"""Verify paired-edge dimensions, pose projection, and continuity checks."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.poses import local_offset, make_pose


@pytest.mark.parametrize("polarity", ["bright", "dark"])
def test_caliper_reports_width_and_gap_separately(polarity):
    image = np.zeros((100, 100), np.uint8)
    image[:, 40:60] = 200
    image[47:54] = 0
    if polarity == "dark":
        image = 200 - image
    block = builtin_registry().create(
        "inspect.bead_calipers",
        parameters={
            "polarity": polarity,
            "scan_count": 5,
            "scan_span": 40,
            "min_width": 19,
            "max_width": 21,
            "min_pass_fraction": 0.75,
            "maximum_gap": 0,
        },
    )
    result = block.execute({"image": image})
    assert result is not None, block.error
    assert result.outputs["mean_width"] == pytest.approx(20)
    assert result.outputs["pass_fraction"] == 0.8
    assert result.outputs["longest_gap"] == 1
    assert not result.passed
    assert result.fail_reasons[0]["code"] == "bead_gap_above_maximum"


def test_pose_rotates_scan_and_selection_withholds_measurement():
    image = np.zeros((100, 100), np.uint8)
    image[40:60, :] = 200
    pose = make_pose(local_offset(50, 50, 90), [100, 100], {})
    block = builtin_registry().create(
        "inspect.bead_calipers",
        parameters={"start": [-30, 0], "end": [30, 0], "scan_count": 1, "draw_overlay": False},
    )
    result = block.execute({"image": image, "pose": pose})
    assert result is not None, block.error
    assert result.passed
    assert result.outputs["mean_width"] == pytest.approx(20)
    a, b = result.outputs["measurements"][0]["edges"]
    assert a[0] == b[0] == pytest.approx(50)
    assert a[1] > b[1]
    mask = np.full_like(image, 255)
    mask[50, 50] = 0
    clipped = block.execute({"image": image, "pose": pose, "mask": mask})
    assert not clipped.passed
    assert clipped.outputs["mean_width"] is NO_VALUE
    assert clipped.outputs["measurements"][0]["reason"] == "scan_outside_selection"


@pytest.mark.local_examples
def test_caliper_project_measures_demo_rectangle():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples/applications/bead_calipers/bead_calipers.json"
    )
    graph = Graph.load(path, builtin_registry())
    try:
        graph.run()
        result = graph.blocks["calipers"].last_result
        assert result is not None, graph.blocks["calipers"].error
        assert result.passed
        assert result.outputs["mean_width"] == pytest.approx(126, abs=0.5)
    finally:
        graph.close()


def test_search_windows_keep_outer_edges_independent_of_width_tolerance():
    image = np.full((80, 100), 60, np.uint8)
    image[:, 30:70] = 110
    image[:, 43:57] = 240
    block = builtin_registry().create(
        "inspect.bead_calipers",
        parameters={
            "start": [10, 40], "end": [90, 40], "scan_count": 1,
            "min_gradient": 8, "min_width": 1, "max_width": 38, "draw_overlay": False,
        },
    )
    unrestricted = block.execute({"image": image})
    assert unrestricted is not None, block.error
    assert unrestricted.outputs["mean_width"] == pytest.approx(14, abs=0.5)

    block.parameters.update(first_edge_window=[0.16, 0.35], second_edge_window=[0.65, 0.83])
    guided = block.execute({"image": image})
    assert guided is not None, block.error
    assert guided.outputs["mean_width"] == pytest.approx(40, abs=0.5)
    assert guided.outputs["measurements"][0]["reason"] == "width_out_of_tolerance"
    assert not guided.passed and guided.outputs["longest_gap"] == 0
    assert len(guided.drawings["Caliper search bands"].objects) == 2

    block.parameters["second_edge_window"] = [0.9, 1]
    missing = block.execute({"image": image})
    assert missing is not None, block.error
    assert missing.outputs["mean_width"] is NO_VALUE
    assert missing.outputs["measurements"][0]["reason"] == "edge_pair_missing"
    assert missing.outputs["longest_gap"] == 1

    block.parameters["first_edge_window"] = [0.8, 0.2]
    assert block.execute({"image": image}) is None
    assert "increasing fractions" in block.error


@pytest.mark.local_examples
def test_guided_weld_replay_rebasing_preserves_tickets_and_overlay(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/applications/bead_calipers"
    saved = tmp_path / "guided weld.json"
    with ProjectSession.open(root / "guided_search.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        names = [Path(path).name for path in graph.blocks["source"].parameters["paths"]]
        for name in names:
            graph.run()
            calipers = graph.blocks["calipers"].last_result
            assert calipers is not None, graph.blocks["calipers"].error
            assert calipers.outputs["pass_fraction"] == 1
            assert graph.blocks["judge"].last_result.outputs["judgment"]["passed"]
            assert calipers.payloads["measurements"]["ticket"]["value"] == name
            np.testing.assert_array_equal(
                graph.blocks["review"].last_result.outputs["image"], calipers.outputs["overlay"],
            )
        assert all(row["edges"][1][1] >= 265 for row in calipers.outputs["measurements"])
        assert [(row["filename"], row["state"]) for row in graph.filmstrip.snapshot()] == [
            (name, "pass") for name in names
        ]
