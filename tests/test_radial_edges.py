"""Verify pose-relative radial edge sampling and photographed PCB controls."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.poses import make_pose
from opencv_dataflow.radial_edges import InspectRadialEdges
from opencv_dataflow.tickets import TicketClock


def test_radial_search_scales_with_the_pose_and_reports_local_radii():
    image = np.full((120, 140), 215, np.uint8)
    cv2.circle(image, (75, 62), 20, 18, -1)
    ticket = TicketClock().issue("camera")
    payload = {"spatial": frame([140, 120], "camera"), "ticket": ticket}
    pose = make_pose([[2, 0, 75], [0, 2, 62], [0, 0, 1]], [140, 120], payload)
    block = InspectRadialEdges()
    result = block.execute({"image": ValuePacket(image, payload), "pose": pose})
    assert result is not None and result.passed, block.error
    assert result.outputs["pass_fraction"] == 1
    assert result.outputs["median_radius"] == pytest.approx(10, abs=0.6)
    assert len(result.outputs["points"]) == 48
    assert result.outputs["report"]["units"] == "pose_px"
    assert result.payloads["report"]["ticket"] == ticket
    assert result.drawings["Accepted radius limits"].source == "image"


def test_radial_edge_selection_does_not_use_the_acceptance_limits_to_find_an_edge():
    image = np.full((85, 85), 240, np.uint8)
    cv2.circle(image, (42, 42), 15, 80, -1)
    cv2.circle(image, (42, 42), 8, 8, -1)
    block = InspectRadialEdges(parameters={"center": [42, 42]})
    first = block.execute({"image": image})
    assert first is not None and first.passed, block.error
    assert 7 <= first.outputs["median_radius"] <= 8

    block.parameters["edge_selection"] = "strongest"
    strongest = block.execute({"image": image})
    assert strongest is not None and not strongest.passed, block.error
    report = strongest.outputs["report"]
    assert report["detected_spokes"] == 48 and report["passing_spokes"] == 0
    assert report["median_detected_radius"] == pytest.approx(15, abs=0.6)
    assert [reason["code"] for reason in strongest.fail_reasons] == [
        "radial_edge_radius_out_of_range",
    ]


def test_radial_masked_neighborhoods_withhold_spokes_instead_of_creating_edges():
    image = np.full((85, 85), 240, np.uint8)
    cv2.circle(image, (42, 42), 8, 8, -1)
    mask = np.full_like(image, 255)
    mask[:, 43:] = 0
    block = InspectRadialEdges(parameters={"center": [42, 42]})
    result = block.execute({"image": image, "mask": mask})
    assert result is not None and not result.passed, block.error
    report = result.outputs["report"]
    assert report["observed_spokes"] < 30
    assert report["detected_spokes"] == report["observed_spokes"]
    assert [reason["code"] for reason in result.fail_reasons] == [
        "radial_edge_insufficient_observation",
    ]
    assert all(row["radius"] is None for row in report["spokes"] if row["status"] == "unobserved")


@pytest.mark.local_examples
def test_photographed_radial_opening_preserves_ticket_and_graphics_after_save_as(tmp_path):
    case = Path(__file__).parents[1] / "examples/applications/pose_inspection"
    saved = tmp_path / "radial_saved.json"
    with ProjectSession.open(case / "radial_opening.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        cases = [
            (40, 1, True, None), (47, 1, True, None),
            (0, 0, False, "radial_edge_insufficient_transitions"),
            (0, 1, False, "radial_edge_radius_out_of_range"),
        ]
        for spokes, area_count, passed, reason in cases:
            graph.run()
            block = graph.blocks["radial"]
            assert block.last_result is not None, block.error
            assert block.last_result.outputs["report"]["passing_spokes"] == spokes
            assert graph.blocks["check"].last_result.outputs["count"] == area_count
            final = graph.blocks["verdict"].last_result
            assert final.final_judgment is passed
            reasons = [entry["code"] for entry in final.fail_reasons]
            assert reasons == ([reason] if reason else [])
            assert "skipped 0" in graph.blocks["render"].last_result.message
        states = [row["state"] for row in graph.filmstrip.snapshot()]
        assert states == ["pass", "pass", "fail", "fail"]


def test_radial_continuity_keeps_unobserved_spokes_separate_from_defects():
    image = np.full((85, 85), 240, np.uint8)
    cv2.circle(image, (42, 42), 8, 8, -1)
    y, x = np.ogrid[-42:43, -42:43]
    mask = np.where((x >= 0) & (np.abs(y) <= 0.35 * x), 0, 255).astype(np.uint8)
    block = InspectRadialEdges(parameters={
        "center": [42, 42],
        "minimum_observed_fraction": 0.7,
        "minimum_pass_fraction": 0.7,
        "maximum_defect_arc_degrees": 0,
        "maximum_unobserved_arc_degrees": 30,
    })
    result = block.execute({"image": image, "mask": mask})
    assert result is not None and not result.passed, block.error
    report = result.outputs["report"]["continuity"]
    assert report["defect_arcs"] == []
    assert len(report["unobserved_arcs"]) == 1
    unobserved = report["unobserved_arcs"][0]
    assert unobserved["start_degrees"] + unobserved["span_degrees"] > 360
    assert report["longest_unobserved_arc_degrees"] == unobserved["span_degrees"]
    assert [reason["code"] for reason in result.fail_reasons] == [
        "radial_edge_unobserved_arc_exceeds_limit",
    ]
    assert "Unobserved rim arcs" in result.drawings
    assert "Rejected rim arcs" not in result.drawings

    block.parameters["maximum_unobserved_arc_degrees"] = unobserved["span_degrees"]
    result = block.execute({"image": image, "mask": mask})
    assert result is not None and result.passed, block.error
    assert "Unobserved rim arcs" not in result.drawings


@pytest.mark.local_examples
def test_photographed_radial_continuity_rejects_only_the_localized_edit_after_save_as(tmp_path):
    case = Path(__file__).parents[1] / "examples/applications/pose_inspection"
    saved = tmp_path / "rim_saved.json"
    with ProjectSession.open(case / "radial_continuity.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        for spokes, span, passed in ((40, 30, True), (47, 7.5, True), (41, 45, False)):
            graph.run()
            radial = graph.blocks["radial"].last_result
            report = radial.outputs["report"]
            assert report["passing_spokes"] == spokes
            assert report["pass_fraction"] >= 0.8
            assert report["continuity"]["longest_defect_arc_degrees"] == span
            assert graph.blocks["check"].last_result.outputs["count"] == 1
            final = graph.blocks["verdict"].last_result
            assert final.final_judgment is passed
            reasons = [reason["code"] for reason in final.fail_reasons]
            assert reasons == ([] if passed else ["radial_edge_defect_arc_exceeds_limit"])
            assert ("Rejected rim arcs" in radial.drawings) is not passed
        assert radial.outputs["report"]["continuity"]["defect_arcs"][-1] == {
            "first_spoke": 46, "start_degrees": 341.25, "span_degrees": 45, "spokes": 6,
        }
        assert [row["state"] for row in graph.filmstrip.snapshot()] == ["pass", "pass", "fail"]
