"""Match zone decisions and routes to individual fresh conveyor packets."""

from copy import deepcopy

import pytest

from opencv_dataflow.conveyor_zone_audit import audit_conveyor_zones
from opencv_dataflow.tickets import TicketClock

CASES = {"lower": "case_1", "upper": "case_2"}
CAPTURE = {"source": "frames", "kind": "string", "value": "belt.png"}


def block(block_id, kind, **ports):
    return {
        "id": block_id,
        "type": kind,
        "emission_packets": ports,
        "emitted": {port: len(packets) for port, packets in ports.items()},
    }


@pytest.fixture
def receipt():
    clock = TicketClock()
    parent = clock.issue("encoder")
    capture = clock.issue(CAPTURE["source"], "external", CAPTURE["value"])
    mapped, reports = [], []
    for name, y, status in [("lower", 26.25, "assigned"), ("upper", 9.75, "held")]:
        ticket = clock.issue("unpack")
        payload = {"ticket": ticket, "parent_ticket": parent}
        fields = {
            "track_id": name,
            "plane_frame": "belt",
            "units": "mm",
            "point_physical": [42.5, y],
        }
        mapped.append(
            {
                "value": {
                    **fields,
                    "model": "conveyor_plane_arrival_v1",
                    "arrival_ticket": ticket,
                    "window_query_ticket": parent,
                    "window_query_count": 294,
                    "source_capture_after": capture,
                },
                "payload": payload,
            }
        )
        reports.append(
            {
                "value": {
                    **fields,
                    "model": "conveyor_zone_report_v1",
                    "status": status,
                    "matches": [name],
                    "edge_clearance": 2.5 if status == "assigned" else 1.25,
                    **({"reason": "conveyor_zone_edge_clearance"} if status == "held" else {}),
                },
                "payload": payload,
            }
        )
    assigned = deepcopy(mapped[0])
    assigned["value"]["zone"] = "lower"
    blocks = [
        block("map", "calibration.map_conveyor_crossings", mapped=mapped),
        block("zone", "inspection.assign_conveyor_zone", report=reports, assigned=[assigned]),
        block("route", "flow.case", case_1=[deepcopy(assigned)], case_2=[]),
    ]
    return {"runs": [{"blocks": blocks}], "complete": True, "stop_reason": "sources_exhausted"}


def audit(receipt, expectations=None):
    return audit_conveyor_zones(receipt, "map", "zone", "route", CASES, expectations=expectations)


def test_audit_keeps_two_arrivals_on_one_encoder_ticket_distinct(receipt):
    result = audit(receipt)
    assert result["passed"] and result["counts"] == {"assigned": 1, "held": 1}
    accepted, held = result["arrivals"]
    assert accepted["parent_ticket"] == held["parent_ticket"]
    assert accepted["arrival_ticket"] != held["arrival_ticket"]
    assert accepted["route_ports"] == ["case_1"]
    assert held["route_ports"] == [] and held["reason"] == "conveyor_zone_edge_clearance"


@pytest.mark.parametrize(
    ("fault", "issue"),
    [
        ("wrong_case", "route_port_mismatch"),
        ("wrong_parent", "route_packet_mismatch"),
        ("missing_capture", "capture_incomplete"),
        ("extra_route", "held_arrival_emitted"),
        ("missing_decision", "zone_report_count"),
        ("duplicate", "duplicate_mapped_arrival"),
        ("incomplete", "incomplete_replay"),
    ],
)
def test_audit_identifies_unresolved_or_misrouted_arrivals(receipt, fault, issue):
    mapper, zone, route = receipt["runs"][0]["blocks"]
    outputs = route["emission_packets"]
    if fault == "wrong_case":
        outputs["case_1"], outputs["case_2"] = [], outputs["case_1"]
        route["emitted"] = {"case_1": 0, "case_2": 1}
    elif fault == "wrong_parent":
        outputs["case_1"][0]["payload"]["parent_ticket"] = TicketClock().issue("other")
    elif fault == "missing_capture":
        outputs.pop("case_1")
    elif fault == "extra_route":
        held = mapper["emission_packets"]["mapped"][1]
        outputs["case_2"] = [held]
        route["emitted"]["case_2"] = 1
    elif fault == "missing_decision":
        zone["emission_packets"]["report"].pop()
        zone["emitted"]["report"] -= 1
    elif fault == "duplicate":
        receipt["runs"].append(deepcopy(receipt["runs"][0]))
    elif fault == "incomplete":
        receipt.update(complete=False, stop_reason="max_runs")
    result = audit(receipt)
    assert not result["passed"]
    assert issue in {item["code"] for item in result["issues"]}


@pytest.fixture
def labels():
    return {
        "schema": "conveyor_zone_expectations_v1",
        "plane_frame": "belt",
        "units": "mm",
        "maximum_position_error": 0.25,
        "arrivals": [
            {
                "id": "lower_part",
                "capture": CAPTURE,
                "query_count": 294,
                "point_physical": [42.25, 26.25],
                "outcome": {"status": "assigned", "zone": "lower"},
            },
            {
                "id": "upper_part",
                "capture": CAPTURE,
                "query_count": 294,
                "point_physical": [42.5, 9.75],
                "outcome": {"status": "held", "reason": "conveyor_zone_edge_clearance"},
            },
        ],
    }


def test_labeled_arrivals_share_capture_and_count_but_match_by_position(receipt, labels):
    result = audit(receipt, labels)
    assert result["passed"] and result["expectations"]["counts"] == {"verified": 2}
    lower, upper = result["expectations"]["arrivals"]
    assert lower["position_error"] == 0.25 and upper["position_error"] == 0.0
    assert lower["arrival_ticket"] != upper["arrival_ticket"]


@pytest.mark.parametrize(
    ("fault", "issue"),
    [
        ("wrong_hold", "expected_outcome_mismatch"),
        ("missing_arrival", "expected_arrival_missing"),
        ("new_arrival", "unexpected_arrival"),
        ("moved", "position_outside_tolerance"),
        ("lost_identity", "ambiguous_expected_arrival"),
        ("wrong_units", "expectation_coordinate_mismatch"),
    ],
)
def test_labeled_audit_finds_changes_in_an_internally_consistent_run(receipt, labels, fault, issue):
    mapper, zone, _ = receipt["runs"][0]["blocks"]
    if fault == "wrong_hold":
        zone["emission_packets"]["report"][1]["value"]["reason"] = "conveyor_zone_ambiguous"
    elif fault == "missing_arrival":
        mapper["emission_packets"]["mapped"].pop()
        mapper["emitted"]["mapped"] -= 1
        zone["emission_packets"]["report"].pop()
        zone["emitted"]["report"] -= 1
    elif fault == "new_arrival":
        labels["arrivals"].pop()
    elif fault == "moved":
        labels["arrivals"][0]["point_physical"] = [44.0, 26.25]
    elif fault == "lost_identity":
        labels["maximum_position_error"] = 20
    elif fault == "wrong_units":
        labels["units"] = "cm"
    assert audit(receipt)["passed"]
    result = audit(receipt, labels)
    assert not result["passed"]
    assert issue in {item["code"] for item in result["issues"]}
