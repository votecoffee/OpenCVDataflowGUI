"""Reconcile conveyor zone reports and case outputs from an offline run receipt."""

from collections import Counter, defaultdict

from .tickets import ticket_key, validate_ticket

CASE_PORTS = ("case_1", "case_2", "case_3", "case_4", "default")
POINT_FIELDS = ("track_id", "point_physical", "plane_frame", "units")


def _find_blocks(run, specifications, cycle):
    if not isinstance(run, dict) or not isinstance(run.get("blocks"), list):
        raise ValueError(f"Invalid detailed block records on cycle {cycle}")
    for block_id, type_id in specifications:
        matches = [
            node for node in run["blocks"] if isinstance(node, dict) and node.get("id") == block_id
        ]
        if len(matches) != 1 or matches[0].get("type") != type_id:
            raise ValueError(
                f"Expected one top-level {type_id} block {block_id!r} on cycle {cycle}"
            )
        yield matches[0]


def _packets(block, ports, required, issue):
    packets = defaultdict(list)
    capture, counts = block.get("emission_packets", {}), block.get("emitted")
    if not isinstance(capture, dict) or not isinstance(counts, dict):
        raise ValueError(f"Invalid emission receipt from {block['id']!r}")
    if block.get("state") == "error":
        issue("block_error", block=block["id"])
    for port in ports:
        count = counts.get(port, 0)
        entries = capture.get(port)
        if port not in capture and port not in required and type(count) is int and count == 0:
            continue
        if type(count) is not int or not isinstance(entries, list) or len(entries) != count:
            issue("capture_incomplete", block=block["id"], port=port)
            continue
        for entry in entries:
            try:
                payload, value = entry["payload"], entry["value"]
                key = ticket_key(payload["ticket"])
                validate_ticket(payload["parent_ticket"])
                if not isinstance(value, dict):
                    raise ValueError("Expected a data record")
            except KeyError, OverflowError, TypeError, ValueError:
                issue("invalid_packet", block=block["id"], port=port)
                continue
            packets[key].append((port, value, payload))
    return packets


def _same_tickets(left, right):
    return left["ticket"] == right["ticket"] and left["parent_ticket"] == right["parent_ticket"]


def _check_arrival(packet, decisions, routes, cases, cycle, issue):
    _, arrival, payload = packet
    row = {
        "cycle": cycle,
        "arrival_ticket": payload["ticket"],
        "parent_ticket": payload["parent_ticket"],
        "track_id": arrival.get("track_id"),
        "capture": arrival.get("source_capture_after"),
        "plane_frame": arrival.get("plane_frame"),
        "units": arrival.get("units"),
        "query_count": arrival.get("window_query_count"),
        "point_physical": arrival.get("point_physical"),
        "status": "unresolved",
        "route_ports": [port for port, _, _ in routes],
    }

    def problem(code):
        issue(code, arrival_ticket=payload["ticket"])

    if (
        arrival.get("model") != "conveyor_plane_arrival_v1"
        or arrival.get("arrival_ticket") != payload["ticket"]
        or arrival.get("window_query_ticket") != payload["parent_ticket"]
        or not isinstance(arrival.get("point_physical"), list)
        or len(arrival["point_physical"]) != 2
        or type(row["query_count"]) is not int
    ):
        problem("mapped_arrival_mismatch")
        return row
    reports = [(value, context) for port, value, context in decisions if port == "report"]
    assigned = [(value, context) for port, value, context in decisions if port == "assigned"]
    if len(reports) != 1:
        problem("zone_report_count")
        return row
    report, report_payload = reports[0]
    if (
        report.get("model") != "conveyor_zone_report_v1"
        or not _same_tickets(payload, report_payload)
        or any(field not in report or report[field] != arrival.get(field) for field in POINT_FIELDS)
    ):
        problem("zone_report_mismatch")
        return row
    status, matches = report.get("status"), report.get("matches")
    row.update(matches=matches, edge_clearance=report.get("edge_clearance"))
    if status == "held" and isinstance(report.get("reason"), str) and report["reason"]:
        row.update(status=status, reason=report["reason"])
        if assigned or routes:
            problem("held_arrival_emitted")
        return row
    if status != "assigned" or not isinstance(matches, list) or len(matches) != 1:
        problem("invalid_zone_decision")
        return row
    name = matches[0]
    if not isinstance(name, str) or name not in cases:
        problem("zone_has_no_expected_case")
        return row
    expected_port = cases[name]
    row.update(status=status, zone=name, expected_port=expected_port)
    assignment = {**arrival, "zone": name}
    if (
        len(assigned) != 1
        or assigned[0][0] != assignment
        or not _same_tickets(payload, assigned[0][1])
    ):
        problem("zone_assignment_mismatch")
    if row["route_ports"] != [expected_port]:
        problem("route_port_mismatch")
    elif routes[0][1] != assignment or not _same_tickets(payload, routes[0][2]):
        problem("route_packet_mismatch")
    return row


def audit_conveyor_zones(receipt, mapper, zone, route, cases, *, expectations=None):
    """Account for every fresh mapped packet using separately supplied zone-to-port expectations."""
    if not isinstance(receipt, dict) or not isinstance(receipt.get("runs"), list):
        raise ValueError("Use a detailed run receipt with captured emission packets")
    if (
        not isinstance(cases, dict)
        or not cases
        or any(
            not isinstance(name, str) or not name.strip() or port not in CASE_PORTS
            for name, port in cases.items()
        )
    ):
        raise ValueError(
            "Supply expected zone-to-port mappings for case_1 through case_4 or default"
        )
    expected_routes = set(cases.values())
    specs = (
        (mapper, "calibration.map_conveyor_crossings"),
        (zone, "inspection.assign_conveyor_zone"),
        (route, "flow.case"),
    )
    seen, results, issues = set(), [], []
    for cycle, run in enumerate(receipt["runs"], 1):

        def issue(code, **detail):
            issues.append({"cycle": cycle, "code": code, **detail})

        source, check, switch = _find_blocks(run, specs, cycle)
        mapped = _packets(source, ("mapped",), {"mapped"}, issue)
        decisions = _packets(check, ("report", "assigned"), {"report", "assigned"}, issue)
        routes = _packets(switch, CASE_PORTS, expected_routes, issue)
        for key in dict.fromkeys((*decisions, *routes)):
            if key not in mapped:
                _, _, payload = (decisions.get(key) or routes[key])[0]
                issue("unpaired_downstream_packet", arrival_ticket=payload["ticket"])
        for key, packets in mapped.items():
            if key in seen or len(packets) != 1:
                issue("duplicate_mapped_arrival", arrival_ticket=packets[0][2]["ticket"])
                continue
            seen.add(key)
            results.append(
                _check_arrival(
                    packets[0], decisions.get(key, ()), routes.get(key, ()), cases, cycle, issue
                )
            )
    complete = receipt.get("complete") is True and receipt.get("stop_reason") == "sources_exhausted"
    if not complete:
        issues.append({"code": "incomplete_replay"})
    if not results:
        issues.append({"code": "no_mapped_arrivals"})
    program = receipt.get("program", {})
    if not isinstance(program, dict):
        raise ValueError("Invalid program state in detailed run receipt")
    if program.get("error"):
        issues.append({"code": "program_error"})
    audit = {
        "model": "conveyor_zone_audit_v1",
        "replay_complete": complete,
        "project_revision": receipt.get("revision"),
        "mapper": mapper,
        "zone_block": zone,
        "route_block": route,
        "cases": dict(cases),
        "counts": dict(sorted(Counter(row["status"] for row in results).items())),
        "arrivals": results,
        "issues": issues,
    }
    if expectations is not None:
        from .conveyor_zone_expectations import compare_zone_expectations

        comparison = compare_zone_expectations(expectations, results)
        audit["expectations"] = comparison
        issues.extend(comparison["issues"])
    audit["passed"] = not issues
    return audit
