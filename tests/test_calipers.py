"""Verify paired-edge dimensions, pose projection, and continuity checks."""

from pathlib import Path
from shutil import copy2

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


def test_rejected_run_joins_missing_and_out_of_tolerance_scans():
    image = np.zeros((100, 100), np.uint8)
    image[:, 40:60] = 200
    image[29:32, 50:60] = 0
    image[39:42] = 0
    image[69:72, 35:40] = 200
    block = builtin_registry().create("inspect.bead_calipers", parameters={
        "scan_count": 7, "scan_span": 60, "min_width": 19, "max_width": 21,
        "min_pass_fraction": 0.55, "maximum_gap": 1, "maximum_rejected_run": 1,
        "draw_overlay": False,
    })
    result = block.execute({"image": image})
    assert result is not None and not result.passed, block.error
    assert result.outputs["pass_fraction"] == pytest.approx(4 / 7)
    assert result.outputs["longest_gap"] == 1
    assert result.outputs["longest_rejected_run"] == 2
    assert {r["code"] for r in result.fail_reasons} == {"bead_rejected_run_above_maximum"}
    line, label = result.drawings["Excess rejected runs"].objects
    assert line.points == ((20, 30), (20, 40))
    assert label.text == "2 rejected scans"

    block.parameters["maximum_rejected_run"] = 2
    equal_limit = block.execute({"image": image})
    assert equal_limit.passed and equal_limit.outputs["longest_rejected_run"] == 2
    assert "Excess rejected runs" not in equal_limit.drawings

    block.parameters["maximum_rejected_run"] = 1.5
    assert block.execute({"image": image}) is None
    assert "whole number" in block.error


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


def test_taught_center_is_independent_of_width_and_edge_search():
    image = np.zeros((80, 100), np.uint8)
    image[:, 34:74] = 200
    block = builtin_registry().create("inspect.bead_calipers", parameters={
        "start": [10, 40], "end": [90, 40], "scan_count": 1, "samples": 161,
        "min_width": 39, "max_width": 41, "max_center_offset": 1,
    })
    result = block.execute({"image": image})
    assert result is not None and not result.passed, block.error
    [row] = result.outputs["measurements"]
    assert row["reason"] == "center_out_of_tolerance"
    assert row["width_in_tolerance"] and not row["center_in_tolerance"]
    assert row["center_offset"] == pytest.approx(3.5, abs=0.5)
    assert result.outputs["longest_gap"] == 0
    assert "bead_center_offset_out_of_tolerance" in {r["code"] for r in result.fail_reasons}

    block.parameters["target_center_offset"] = 4
    taught = block.execute({"image": image})
    assert taught is not None and taught.passed, block.error
    [taught_row] = taught.outputs["measurements"]
    assert taught_row["edges"] == row["edges"]
    assert taught_row["center_error"] == taught_row["center_offset"] - 4
    assert taught_row["center_in_tolerance"]
    [target] = taught.drawings["Target bead centers"].objects
    assert target.points == ((54, 40),)

    block.parameters.update(target_center_offset=-4, min_width=30, max_width=38)
    both = block.execute({"image": image})
    assert both is not None and not both.passed, block.error
    [both_row] = both.outputs["measurements"]
    assert both_row["reason"] == "width_out_of_tolerance"
    assert not both_row["width_in_tolerance"] and not both_row["center_in_tolerance"]
    assert "bead_center_offset_out_of_tolerance" in {r["code"] for r in both.fail_reasons}

    block.parameters["target_center_offset"] = 45
    assert block.execute({"image": image}) is None
    assert "Target center must lie on the scan" in block.error


@pytest.mark.local_examples
def test_weld_position_controls_keep_width_measurements_and_ticketed_verdicts(tmp_path):
    case = Path(__file__).resolve().parents[1] / "examples/applications/bead_calipers"
    project = tmp_path / "saved_weld_positions.json"
    with ProjectSession.open(case / "center_position.json") as session:
        session.save(project)
    with ProjectSession.open(project) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        expected = [(True, -24.188), (False, -4.031), (False, 38.969)]
        for passed, median in expected:
            graph.run()
            calipers = graph.blocks["calipers"].last_result
            assert calipers is not None, graph.blocks["calipers"].error
            rows = calipers.outputs["measurements"]
            assert len(rows) == 7
            assert all(row["width_in_tolerance"] for row in rows)
            assert all(row["center_in_tolerance"] is passed for row in rows)
            measured_center = np.median([row["center_offset"] for row in rows])
            assert measured_center == pytest.approx(median, abs=0.01)
            assert len(calipers.drawings["Target bead centers"].objects) == 7
            judgment = graph.blocks["judge"].last_result.outputs["judgment"]
            assert judgment["passed"] is passed
            assert ("bead_center_offset_out_of_tolerance" in {
                r["code"] for r in judgment["fail_reasons"]
            }) is (not passed)
        assert [row["state"] for row in graph.filmstrip.snapshot()] == ["pass", "fail", "fail"]


@pytest.mark.local_examples
def test_weld_rejected_runs_replay_from_relocated_example(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples"
    case = root / "applications/bead_calipers/rejected_runs.json"
    with ProjectSession.open(case) as session:
        assets = [
            (case.parent / path).resolve()
            for path in session.graph.blocks["source"].parameters["paths"]
        ]
    gallery = tmp_path / "examples"
    relocated = gallery / case.relative_to(root)
    relocated.parent.mkdir(parents=True)
    copy2(case, relocated)
    for asset in assets:
        path = gallery / asset.relative_to(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        copy2(asset, path)

    saved = tmp_path / "weld runs.json"
    with ProjectSession.open(relocated) as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        for name, rejects, longest in zip(
            (path.name for path in assets), ([4], [0, 3, 6], [0, 3, 4]), (1, 1, 2), strict=True,
        ):
            graph.run()
            result = graph.blocks["calipers"].last_result
            assert result.outputs["longest_gap"] == 0
            assert result.outputs["pass_fraction"] == pytest.approx(1 - len(rejects) / 7)
            assert result.outputs["longest_rejected_run"] == longest
            rejected_rows = [row for row in result.outputs["measurements"] if row["reason"]]
            assert [row["scan"] for row in rejected_rows] == rejects
            assert result.payloads["measurements"]["ticket"]["value"] == name
            assert ("Excess rejected runs" in result.drawings) is (longest > 1)
            judgment = graph.blocks["judge"].last_result.outputs["judgment"]
            assert judgment["passed"] is (longest <= 1)
            assert {r["code"] for r in judgment["fail_reasons"]} == (
                {"bead_rejected_run_above_maximum"} if longest > 1 else set()
            )
        filmstrip = graph.filmstrip.snapshot()
        assert [row["state"] for row in filmstrip] == ["pass", "pass", "fail"]
        assert all(row["thumbnail"] for row in filmstrip)
