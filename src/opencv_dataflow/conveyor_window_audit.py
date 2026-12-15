"""Compare fresh conveyor window events with the paired downstream latches."""

from collections import Counter, defaultdict

from .conveyor_arrival_window import ConveyorArrivalWindow
from .conveyor_query_audit import audit_recorded_queries
from .tickets import validate_ticket


def _event_key(row):
    track, count = row.get("track_id"), row.get("arrival_encoder_count")
    if not isinstance(track, str) or not track or type(count) is not int:
        raise ValueError("Window events require a track ID and a whole arrival count")
    return track, count


def _fresh_query(records, block, row):
    ticket = validate_ticket(row.get("window_query_ticket"))
    count = row.get("window_query_count")
    if type(count) is not int or block["payloads"].get("due", {}).get("ticket") != ticket:
        return False
    return any(
        record["id"] == ticket["source"]
        and record["state"] == "pass"
        and any(
            emissions == 1
            and type(record["outputs"].get(port)) is int
            and record["outputs"][port] == count
            and record["payloads"].get(port, {}).get("ticket") == ticket
            for port, emissions in record["emitted"].items()
        )
        for record in records
    )


def _window_events(cycles, block_id):
    terminal = defaultdict(list)
    pending = set()
    issues, resets = [], []
    for cycle, run in enumerate(cycles, 1):
        records = run["blocks"]
        monitors = [record for record in records if record["id"] == block_id]
        if len(monitors) != 1 or monitors[0]["type"] != ConveyorArrivalWindow.type_id:
            raise ValueError(f"Expected one top-level {block_id!r} arrival window on cycle {cycle}")
        block = monitors[0]
        emitted = block["emitted"]
        report_count, due_count = emitted.get("report", 0), emitted.get("due", 0)
        if block["state"] == "error" or report_count > 1 or due_count > 1:
            issues.append({"cycle": cycle, "code": "unresolved_window_output"})
            continue
        if not report_count:
            if due_count:
                issues.append({"cycle": cycle, "code": "window_report_missing"})
            continue
        report = block["outputs"]["report"]
        if report.get("model") != "conveyor_arrival_window_report_v1":
            raise ValueError(f"Invalid arrival window report on cycle {cycle}")
        if "reset" in report:
            reset = report["reset"]
            resets.append({**reset, "cycle": cycle})
            if "discarded_arrivals" in reset:
                discarded = reset["discarded_arrivals"]
                count = reset.get("discarded_pending_arrivals")
                if not isinstance(discarded, list) or type(count) is not int:
                    raise ValueError(f"Invalid discarded arrivals on cycle {cycle}")
                keys = {_event_key(row) for row in discarded}
                if len(keys) != len(discarded) or len(keys) != count or keys != pending:
                    issues.append({"cycle": cycle, "code": "reset_pending_mismatch"})
                else:
                    for row in discarded:
                        terminal[_event_key(row)].append((cycle, "discarded_on_reset", row))
        if report.get("status") == "held":
            issues.append({"cycle": cycle, "code": "window_held", "reason": report.get("reason")})
        pending = {_event_key(row) for row in report["pending"]}
        due = []
        if due_count:
            batch = block["outputs"]["due"]
            due = batch["items"]
            if (
                batch.get("model") != "conveyor_due_arrivals_v1"
                or batch["count"] != len(due)
                or not due
                or batch["encoder_count"] != report["encoder_count"]
            ):
                raise ValueError(f"Invalid due batch on cycle {cycle}")
        if [row["track_id"] for row in due] != report["due"]:
            issues.append({"cycle": cycle, "code": "due_emission_mismatch"})
        for row in due:
            if row.get("window_query_count") != report["encoder_count"] or not _fresh_query(
                records, block, row
            ):
                issues.append({"cycle": cycle, "code": "due_query_mismatch"})
            else:
                terminal[_event_key(row)].append((cycle, "due", row))
        for row in report["missed"]:
            reason = row["reason"]
            if reason not in ("window_skipped", "received_late"):
                raise ValueError(f"Unknown missed-window reason on cycle {cycle}")
            terminal[_event_key(row)].append(
                (cycle, reason, {"observed_encoder_count": report["encoder_count"]})
            )
    return terminal, pending, issues, resets


def audit_window_events(cycles, witnesses, block_id, max_error, *, complete, query_id=None):
    """Audit one monitor's terminal events using already reconciled witness pairs."""
    events, pending, issues, resets = _window_events(cycles, block_id)
    holds = {
        issue["cycle"]: issue.get("reason") for issue in issues if issue["code"] == "window_held"
    }
    predictions = Counter(
        (row["track_id"], row["predicted_encoder_count"])
        for witness in witnesses
        for row in witness["predictions"]
    )
    results, paired = [], set()
    for witness in witnesses:
        result = {"witness_id": witness["witness_id"], "witness_count": witness["encoder_count"]}
        results.append(result)
        if witness["status"] != "verified":
            result["status"] = "prediction_unverified"
            continue
        [prediction] = witness["predictions"]
        key = prediction["track_id"], prediction["predicted_encoder_count"]
        paired.add(key)
        result.update(track_id=key[0], arrival_count=key[1], prediction_cycle=prediction["cycle"])
        matches = events.get(key, ())
        if predictions[key] > 1 or len(matches) > 1:
            result["status"] = "ambiguous_window_event"
            continue
        if not matches:
            if prediction["cycle"] in holds:
                result.update(status="window_held", hold_reason=holds[prediction["cycle"]])
            else:
                result["status"] = "pending" if key in pending else "missing_window_event"
            continue
        cycle, status, row = matches[0]
        result.update(status=status, cycle=cycle)
        if cycle < prediction["cycle"] or key in pending:
            result["status"] = "inconsistent_window_event"
        elif status == "due":
            if (
                row.get("source_capture_after") != prediction["capture"]
                or row.get("crossing_encoder_count") != prediction["crossing_encoder_count"]
            ):
                result["status"] = "inconsistent_window_event"
                continue
            query = row["window_query_count"]
            error = query - witness["encoder_count"]
            result.update(
                query_count=query,
                query_ticket=row["window_query_ticket"],
                trigger_error_counts=error,
                status="verified" if abs(error) <= max_error else "trigger_error_exceeded",
            )
        elif status in ("window_skipped", "received_late"):
            result["observed_encoder_count"] = row["observed_encoder_count"]
    unpaired = [
        {"track_id": track, "arrival_count": count, "cycle": cycle, "status": status}
        for (track, count), matches in events.items()
        if (track, count) not in paired
        for cycle, status, _ in matches
    ]
    counts = Counter(row["status"] for row in results)
    report = {
        "block": block_id,
        "passed": complete and not issues and not unpaired and counts["verified"] == len(results),
        "maximum_trigger_error_counts": max_error,
        "counts": dict(sorted(counts.items())),
        "witnesses": results,
        "unpaired_events": unpaired,
        "issues": issues,
    }
    if resets:
        report["resets"] = resets
    if query_id is not None:
        queries = audit_recorded_queries(cycles, block_id, query_id)
        report["encoder_queries"] = queries
        report["passed"] = report["passed"] and not queries["issues"]
        resumed = {
            gap["after"]["cycle"]: gap for gap in queries["gaps"] if gap["before"] and gap["after"]
        }
        for row in results:
            gap = resumed.get(row.get("cycle"))
            if gap and row.get("observed_encoder_count") == gap["after"]["encoder_count"]:
                row["preceding_query_gap"] = gap
    return report
