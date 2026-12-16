"""Physical conveyor-zone assignment and ticketed offline routing."""

from pathlib import Path
from shutil import copytree

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.conveyor_workplane import AssignConveyorZone
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)
PROJECT = "conveyor_arrival_zones_replay.json"
ZONES = [
    {"name": "near", "bounds": [0, 0, 4, 4]},
    {"name": "far", "bounds": [4, 0, 8, 4]},
]


def assign(point, *, minimum=0, patch=None, wire=None):
    clock = TicketClock()
    ticket, parent = clock.issue("arrival"), clock.issue("query")
    arrival = {
        "model": "conveyor_plane_arrival_v1",
        "track_id": "part_1",
        "arrival_ticket": ticket,
        "window_query_ticket": parent,
        "point_physical": point,
        "plane_frame": "conveyor_belt",
        "units": "mm",
        **(patch or {}),
    }
    context = {"ticket": ticket, "parent_ticket": parent, **(wire or {})}
    block = AssignConveyorZone(parameters={"zones": ZONES, "minimum_clearance": minimum})
    return block.execute({"arrival": ValuePacket(arrival, context)}), arrival


@pytest.mark.parametrize(
    ("point", "minimum", "expected", "clearance"),
    [
        ([2, 1], 1, "near", 1),
        ([0, 0], 0, "near", 0),
        ([4, 2], 0, "conveyor_zone_ambiguous", None),
        ([9, 2], 0, "conveyor_zone_outside", None),
        ([6, 0.99], 1, "conveyor_zone_edge_clearance", 0.99),
    ],
)
def test_assign_only_one_zone_with_inclusive_clearance(point, minimum, expected, clearance):
    result, arrival = assign(point, minimum=minimum)
    assert result.outputs["report"]["edge_clearance"] == clearance
    if expected == "near":
        assert result.passed
        assert result.outputs["assigned"] == {**arrival, "zone": expected}
        assert result.payloads["assigned"]["ticket"] == arrival["arrival_ticket"]
        assert result.payloads["assigned"]["parent_ticket"] == arrival["window_query_ticket"]
    else:
        assert not result.passed
        assert result.outputs["assigned"] is NO_VALUE
        assert result.outputs["report"]["reason"] == expected
        assert result.payloads["report"]["ticket"] == arrival["arrival_ticket"]
        assert result.payloads["report"]["parent_ticket"] == arrival["window_query_ticket"]


@pytest.mark.parametrize(
    ("patch", "wire", "reason"),
    [
        ({"plane_frame": "different_belt"}, {}, "conveyor_zone_coordinate_mismatch"),
        ({"units": "cm"}, {}, "conveyor_zone_coordinate_mismatch"),
        ({"window_query_ticket": None}, {}, "conveyor_zone_ticket_mismatch"),
        ({"arrival_ticket": None}, {}, "conveyor_zone_ticket_mismatch"),
        (
            {},
            {
                "outcome": {
                    "model": "tool_outcome_v1",
                    "passed": False,
                    "chain_passed": False,
                    "source": {"id": "map"},
                }
            },
            "conveyor_zone_failed_arrival",
        ),
    ],
)
def test_hold_on_coordinate_or_provenance_mismatch(patch, wire, reason):
    result, _ = assign([2, 2], patch=patch, wire=wire)
    assert not result.passed
    assert result.outputs["assigned"] is NO_VALUE
    assert result.outputs["report"]["reason"] == reason


@pytest.mark.parametrize(
    ("patch", "field"),
    [
        ({"zones": []}, "zones"),
        ({"zones": [ZONES[0], ZONES[0]]}, "zones"),
        ({"zones": [{"name": "flat", "bounds": [0, 0, 0, 5]}]}, "zones"),
        ({"minimum_clearance": 2}, "minimum_clearance"),
    ],
)
def test_reject_unusable_zone_configurations(patch, field):
    block = AssignConveyorZone()
    with pytest.raises(ValidationError) as error:
        block.validate_parameters({**block.parameters, "zones": ZONES, **patch})
    assert error.value.fields == (field,)


def test_saved_conveyor_lane_assignment_only_routes_qualified_arrivals(tmp_path):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "saved.json"
    with ProjectSession.open(case / PROJECT) as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert validate_graph(session.graph)["valid"]
        receipt = session.run(all_images=True)
    assert receipt["complete"] and receipt["stop_reason"] == "sources_exhausted"
    nominal, guarded, routed, held = [], [], [], []
    for cycle in receipt["runs"]:
        blocks = {row["id"]: row for row in cycle["blocks"]}
        for key, admitted in (("nominal_zones", nominal), ("guarded_zones", guarded)):
            node = blocks[key]
            if node["emitted"].get("assigned"):
                row = node["outputs"]["assigned"]
                admitted.append((row["window_query_count"], row["zone"]))
                assert node["payloads"]["assigned"]["ticket"] == row["arrival_ticket"]
                assert node["payloads"]["assigned"]["parent_ticket"] == row["window_query_ticket"]
            elif key == "guarded_zones" and node["emitted"].get("report"):
                report = node["outputs"]["report"]
                held.append((report["point_physical"], report["edge_clearance"], report["reason"]))
        route = blocks["lane_route"]
        for output in ("case_1", "case_2", "default"):
            if route["emitted"].get(output):
                row = route["outputs"][output]
                routed.append((output, row["window_query_count"]))
                assert route["payloads"][output]["ticket"] == row["arrival_ticket"]
                assert route["payloads"][output]["parent_ticket"] == row["window_query_ticket"]
    assert nominal == [(294, "lower_lane"), (329, "upper_lane")]
    assert guarded == [(294, "lower_lane")]
    assert routed == [("case_1", 294)]
    assert held == [([42.5, 9.75], 1.25, "conveyor_zone_edge_clearance")]
