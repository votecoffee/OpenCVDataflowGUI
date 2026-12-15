"""Find gaps in the recorded query stream observed by an arrival window."""

from .encoder_query_replay import RecordedEncoderQueries
from .tickets import validate_ticket


def _missing_ranges(readings):
    gaps = []
    start = None
    for index, reading in enumerate([*readings, None]):
        if reading == "missing":
            if start is None:
                start = index
        elif start is not None:
            gaps.append(
                {
                    "first_cycle": start + 1,
                    "last_cycle": index,
                    "missing_cycles": index - start,
                    "before": readings[start - 1] if start else None,
                    "after": reading,
                }
            )
            start = None
    return gaps


def audit_recorded_queries(cycles, window_id, query_id):
    """Use fresh query reports and match observed samples to the monitor's encoder ticket."""
    readings, issues = [], []
    matched = 0
    for cycle, run in enumerate(cycles, 1):
        records = run["blocks"]
        sources = [record for record in records if record["id"] == query_id]
        if len(sources) != 1 or sources[0]["type"] != RecordedEncoderQueries.type_id:
            raise ValueError(
                f"Expected one top-level {query_id!r} encoder recording on cycle {cycle}"
            )
        source = sources[0]
        monitor = next(record for record in records if record["id"] == window_id)
        source_emitted = source["emitted"]
        readings.append(None)
        if source["state"] == "error" or source_emitted.get("report", 0) > 1:
            issues.append({"cycle": cycle, "code": "encoder_query_report_unavailable"})
            continue
        count_emitted = source_emitted.get("value", 0)
        ticket_emitted = source_emitted.get("ticket", 0)
        if not source_emitted.get("report"):
            if count_emitted or ticket_emitted:
                issues.append({"cycle": cycle, "code": "encoder_query_report_missing"})
            continue

        report = source["outputs"]["report"]
        count = report.get("encoder_count")
        status = report.get("status")
        if report.get("model") != "encoder_query_replay_report_v1":
            raise ValueError(f"Invalid encoder recording report on cycle {cycle}")
        monitor_report = monitor["outputs"].get("report", {})
        if status == "missing_reading":
            if count is not None or count_emitted or ticket_emitted:
                issues.append({"cycle": cycle, "code": "invalid_missing_encoder_reading"})
            elif (
                monitor["emitted"].get("report") == 1
                and monitor_report.get("status") == "monitoring"
            ):
                issues.append({"cycle": cycle, "code": "encoder_query_gap_conflict"})
            else:
                readings[-1] = "missing"
            continue
        if (
            status != "reading"
            or type(count) is not int
            or count_emitted != 1
            or ticket_emitted != 1
            or type(source["outputs"].get("value")) is not int
            or source["outputs"]["value"] != count
        ):
            issues.append({"cycle": cycle, "code": "invalid_encoder_reading"})
            continue
        ticket = validate_ticket(source["payloads"].get("value", {}).get("ticket"))
        if (
            ticket["source"] != query_id
            or monitor["emitted"].get("report") != 1
            or monitor["payloads"].get("report", {}).get("ticket") != ticket
            or monitor_report.get("status") != "monitoring"
            or monitor_report.get("encoder_count") != count
        ):
            issues.append({"cycle": cycle, "code": "encoder_query_not_observed"})
            continue
        matched += 1
        readings[-1] = {"cycle": cycle, "encoder_count": count, "query_ticket": ticket}

    if cycles and not matched:
        issues.append({"code": "encoder_query_source_unverified"})
    return {
        "block": query_id,
        "matched_readings": matched,
        "gaps": _missing_ranges(readings),
        "issues": issues,
    }
