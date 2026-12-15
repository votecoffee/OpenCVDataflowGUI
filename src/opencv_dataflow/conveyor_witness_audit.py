"""Audit a completed conveyor replay without executing the saved project."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import mean, median, stdev

from .conveyor_arrival_offset import ApplyConveyorOffset, _approved_qualification
from .conveyor_crossing import ConveyorLineCrossings
from .conveyor_witness import VerifyConveyorCrossings, _capture_key, _witness_index, witness_digest
from .parameter_validation import NumericRange


def _key_or_none(ticket):
    try:
        return _capture_key(ticket)
    except ValueError:
        return None


def _observe_captures(record, camera_sources, cycle, issues):
    if record.get("id") not in camera_sources:
        return set()
    if record.get("state") == "error":
        issues.append({"cycle": cycle, "block": record["id"], "code": "capture_source_error"})
    captures = set()
    for port, count in record["emitted"].items():
        if count > 1:
            issues.append({"cycle": cycle, "block": record["id"], "code": "multiple_emissions"})
        if count:
            ticket = record["payloads"].get(port, {}).get("ticket")
            key = _key_or_none(ticket)
            if key and key[0] == record["id"]:
                captures.add(key)
    return captures


def _prediction_signatures(record, cycle, issues, *, corrected=False):
    port = "arrivals" if corrected else "crossings"
    count = record["emitted"].get(port, 0)
    if count > 1 or record.get("state") == "error":
        code = "unresolved_arrival_source" if corrected else "unresolved_crossing_source"
        issues.append({"cycle": cycle, "block": record["id"], "code": code})
        return Counter()
    if not count:
        return Counter()
    count_field = "arrival_encoder_count" if corrected else "crossing_encoder_count"
    return Counter(
        (
            row["track_id"],
            _key_or_none(row.get("source_capture_after")),
            row["crossing_encoder_count"],
            row[count_field],
        )
        for row in record["outputs"][port]["items"]
    )


def _corrected_signatures(record, line_id, cycle, issues, qualification):
    signatures = _prediction_signatures(record, cycle, issues, corrected=True)
    if signatures:
        if record["emitted"].get("report") != 1:
            issues.append({"cycle": cycle, "block": record["id"], "code": "offset_report_missing"})
            return signatures
        report = record["outputs"].get("report", {})
        if report.get("crossings_source") != line_id:
            raise ValueError(f"Offset on cycle {cycle} received crossings from a different block")
        if qualification is not None:
            provenance = report.get("qualification", {})
            if any(provenance.get(key) != value for key, value in qualification.items()) or any(
                arrival - crossing != qualification["offset_counts"]
                for _, _, crossing, arrival in signatures
            ):
                issues.append(
                    {
                        "cycle": cycle,
                        "block": record["id"],
                        "code": "applied_qualification_mismatch",
                    }
                )
    return signatures


def _line_diagnostics(record, cycle):
    if record["emitted"].get("report") != 1:
        return ()
    report = record["outputs"].get("report", {})
    if report.get("model") != "conveyor_crossing_report_v1":
        return ()
    return [{"cycle": cycle, **row} for row in report.get("diagnostics", ())]


def _verifier_rows(record, digest, source_id, basis, cycle, issues):
    block_id = record["id"]
    if record.get("type") != VerifyConveyorCrossings.type_id:
        raise ValueError(f"{block_id!r} must identify a top-level Verify conveyor crossings block")
    if record.get("state") == "error":
        issues.append({"cycle": cycle, "block": block_id, "code": "verification_error"})
    count = record["emitted"].get("report", 0)
    if count > 1:
        issues.append({"cycle": cycle, "block": block_id, "code": "multiple_verifier_reports"})
        return []
    if not count:
        return []
    report = record["outputs"].get("report", {})
    if "witness_sha256" not in report:
        raise ValueError("Run the project again with a verifier that emits a witness digest")
    if report["witness_sha256"] != digest:
        raise ValueError(f"Witness recording does not match the verifier receipt on cycle {cycle}")
    allowed_sources = (source_id,) if basis == "corrected_arrival" else (None, source_id)
    if report.get("crossings_source") not in allowed_sources:
        raise ValueError(f"Verifier on cycle {cycle} received predictions from a different block")
    if report.get("estimate_basis", "crossing") != basis:
        raise ValueError(f"Verifier on cycle {cycle} used a different encoder count basis")
    rows = report["rows"]
    if report["crossing_count"] != len(rows):
        for code in report["failed_checks"] or ["unresolved_prediction_batch"]:
            issues.append({"cycle": cycle, "block": block_id, "code": code})
    if basis == "corrected_arrival":
        maximum = NumericRange(0, whole=True).check(
            report.get("maximum_error_counts"), "Maximum error counts"
        )
        return [{**row, "cycle": cycle, "maximum_error_counts": maximum} for row in rows]
    return [{"cycle": cycle, **row} for row in rows]


def _pair_result(key, witness, rows, camera_cycles, complete):
    predictions = rows.get(key, [])
    observations = camera_cycles[key]
    if observations > 1:
        status = "ambiguous_capture"
    elif len(predictions) > 1:
        status = "ambiguous_prediction"
    elif not predictions:
        if not complete:
            status = "unresolved"
        else:
            status = "missed_prediction" if observations else "capture_not_replayed"
    elif not observations:
        status = "capture_not_replayed" if complete else "unresolved"
    elif predictions[0]["reason"] is not None:
        status = "rejected_prediction"
    elif predictions[0].get("witness_id") != witness["id"]:
        status = "unresolved"
    else:
        status = "verified"
    return {
        "witness_id": witness["id"],
        "capture": witness["capture"],
        "direction": witness["direction"],
        "encoder_count": witness["encoder_count"],
        "capture_cycles": observations,
        "status": status,
        "predictions": predictions,
    }


def _timing_error(result):
    if result["status"] not in ("verified", "rejected_prediction"):
        return None
    [prediction] = result["predictions"]
    if prediction["reason"] not in (None, "conveyor_witness_error_exceeded"):
        return None
    estimate = prediction["predicted_encoder_count"]
    measured = result["encoder_count"]
    if (
        type(estimate) is not int
        or prediction.get("witness_id") != result["witness_id"]
        or type(prediction.get("witness_encoder_count")) is not int
        or prediction["witness_encoder_count"] != measured
        or type(prediction.get("error_counts")) is not int
        or prediction["error_counts"] != measured - estimate
    ):
        raise ValueError(f"Inconsistent encoder evidence for witness {result['witness_id']!r}")
    return measured - estimate


def _timing_summary(results, *, uncorrected=False):
    paired = []
    for result in results:
        error = _timing_error(result)
        if error is None:
            continue
        within_tolerance = result["status"] == "verified"
        if uncorrected:
            [prediction] = result["predictions"]
            base = prediction.get("crossing_encoder_count")
            if (
                type(base) is not int
                or prediction.get("uncorrected_error_counts") != result["encoder_count"] - base
            ):
                raise ValueError(
                    f"Inconsistent original encoder count for witness {result['witness_id']!r}"
                )
            error = result["encoder_count"] - base
            within_tolerance = abs(error) <= prediction["maximum_error_counts"]
        paired.append((result["witness_id"], error, within_tolerance))
    errors = [error for _, error, _ in paired]
    absolute = [abs(error) for error in errors]
    within = sum(passes for _, _, passes in paired)
    worst = max(absolute, default=None)
    return {
        "measurement_count": len(errors),
        "within_tolerance_count": within,
        "outside_tolerance_count": len(errors) - within,
        "unmeasured_witness_count": len(results) - len(errors),
        "mean_signed_error_counts": mean(errors) if errors else None,
        "median_signed_error_counts": median(errors) if errors else None,
        "mean_absolute_error_counts": mean(absolute) if absolute else None,
        "rms_error_counts": sqrt(mean(error * error for error in errors)) if errors else None,
        "repeatability_stdev_counts": stdev(errors) if len(errors) > 1 else None,
        "max_absolute_error_counts": worst,
        "worst_witness_ids": [identifier for identifier, error, _ in paired if abs(error) == worst],
    }


def _independence_check(qualification, witness, index, digest, issues):
    document, _, camera, provenance, prior_captures = _approved_qualification(qualification)
    overlapping_ids = [row["id"] for key, row in index.items() if key in prior_captures]
    reused_recording = witness["run_id"] in (
        provenance["fit_run_id"],
        provenance["holdout_run_id"],
    ) or digest in (provenance["fit_witness_sha256"], provenance["holdout_witness_sha256"])
    if reused_recording or overlapping_ids:
        issues.append({"code": "qualification_witness_reuse"})
    if (
        document.get("line") != witness.get("line")
        or document.get("spatial") != witness.get("spatial")
        or {key[0] for key in index} != {camera}
        or {row["direction"] for row in index.values()} != {document["direction"]}
    ):
        issues.append({"code": "qualification_witness_scope_mismatch"})
    return provenance, {
        "qualification_sha256": provenance["qualification_sha256"],
        "independent_recording": not issues,
        "overlapping_witness_ids": overlapping_ids,
    }


def audit_conveyor_witnesses(
    receipt,
    witness,
    block_id,
    *,
    line_id=None,
    offset_id=None,
    qualification=None,
    window_id=None,
    maximum_trigger_error_counts=None,
    query_id=None,
):
    """Reconcile every labeled witness with fresh outputs in a saved run receipt."""
    if not isinstance(receipt, dict) or not isinstance(receipt.get("runs"), list):
        raise ValueError("Use a detailed saved run receipt from run --all-images --report")
    if window_id is not None:
        if offset_id is None or maximum_trigger_error_counts is None:
            raise ValueError("Select --offset and --maximum-trigger-error-counts for --window")
        NumericRange(0, whole=True).check(
            maximum_trigger_error_counts, "Maximum trigger error counts"
        )
    elif maximum_trigger_error_counts is not None:
        raise ValueError("Select --window to check a trigger error limit")
    if query_id is not None and window_id is None:
        raise ValueError("Select --window to audit recorded encoder queries")
    index = _witness_index(witness)
    digest = witness_digest(witness)
    sources = {key[0] for key in index}
    captures, predictions = Counter(), defaultdict(list)
    diagnostic_counts, capture_diagnostics = Counter(), defaultdict(list)
    issues, unpaired = [], []
    cycles = receipt["runs"]
    provenance = independence = None
    if qualification is not None:
        if offset_id is None:
            raise ValueError("Select the applied offset block for an independent witness audit")
        provenance, independence = _independence_check(
            qualification, witness, index, digest, issues
        )
    if cycles and line_id is None:
        lines = [
            record["id"]
            for record in cycles[0]["blocks"]
            if record.get("type") == ConveyorLineCrossings.type_id
        ]
        if len(lines) != 1:
            raise ValueError("Select the Conveyor inspection line block with --line")
        line_id = lines[0]
    basis = "corrected_arrival" if offset_id is not None else "crossing"
    for cycle, run in enumerate(cycles, 1):
        records = run["blocks"]
        verifier = [record for record in records if record["id"] == block_id]
        if len(verifier) != 1:
            raise ValueError(f"Expected one top-level {block_id!r} verifier on cycle {cycle}")
        line = [record for record in records if record["id"] == line_id]
        if len(line) != 1 or line[0].get("type") != ConveyorLineCrossings.type_id:
            raise ValueError(f"Expected one top-level {line_id!r} inspection line on cycle {cycle}")
        expected = _prediction_signatures(line[0], cycle, issues)
        if offset_id is not None:
            offset = [record for record in records if record["id"] == offset_id]
            if len(offset) != 1 or offset[0].get("type") != ApplyConveyorOffset.type_id:
                raise ValueError(
                    f"Expected one top-level {offset_id!r} offset block on cycle {cycle}"
                )
            adjusted = _corrected_signatures(offset[0], line_id, cycle, issues, provenance)
            if expected != Counter(
                (track, key, raw, raw) for track, key, raw, _ in adjusted.elements()
            ):
                issues.append(
                    {"cycle": cycle, "block": offset_id, "code": "arrival_crossing_mismatch"}
                )
            expected = adjusted
        for note in _line_diagnostics(line[0], cycle):
            diagnostic_counts[note["reason"]] += 1
            key = _key_or_none(note.get("source_capture_after"))
            if key in index:
                capture_diagnostics[key].append(note)
        observed = set()
        for record in records:
            observed.update(_observe_captures(record, sources, cycle, issues))
        captures.update(observed)
        reported = Counter()
        for row in _verifier_rows(verifier[0], digest, offset_id or line_id, basis, cycle, issues):
            key = _key_or_none(row["capture"])
            estimate = row["predicted_encoder_count"]
            original = row.get("crossing_encoder_count") if offset_id is not None else estimate
            reported[row.get("track_id"), key, original, estimate] += 1
            if key in index:
                predictions[key].append(row)
            else:
                unpaired.append(row)
        if expected != reported:
            issues.append({"cycle": cycle, "block": block_id, "code": "crossing_report_mismatch"})
    if not cycles:
        issues.append({"code": "no_replay_cycles"})
    if receipt.get("program", {}).get("error"):
        issues.append({"code": "program_error", "message": receipt["program"]["error"]})
    replay_complete = (
        bool(cycles)
        and receipt.get("complete") is True
        and receipt.get("stop_reason") == "sources_exhausted"
    )
    results = [
        {
            **_pair_result(key, row, predictions, captures, replay_complete and not issues),
            "line_diagnostics": capture_diagnostics[key],
        }
        for key, row in index.items()
    ]
    counts = Counter(row["status"] for row in results)
    report = {
        "model": "conveyor_witness_audit_v1",
        "passed": replay_complete
        and not issues
        and not unpaired
        and counts["verified"] == len(results),
        "replay_complete": replay_complete,
        "project_revision": receipt.get("revision"),
        "stop_reason": receipt.get("stop_reason"),
        "verifier": block_id,
        "inspection_line": line_id,
        "estimate_basis": basis,
        "offset_block": offset_id,
        "independence": independence,
        "run_id": witness["run_id"],
        "witness_sha256": digest,
        "line": witness.get("line"),
        "spatial": witness.get("spatial"),
        "counts": dict(sorted(counts.items())),
        "timing": _timing_summary(results),
        "uncorrected_timing": _timing_summary(results, uncorrected=True) if offset_id else None,
        "witnesses": results,
        "line_diagnostic_counts": dict(sorted(diagnostic_counts.items())),
        "unpaired_predictions": unpaired,
        "issues": issues,
    }
    if window_id is not None:
        from .conveyor_window_audit import audit_window_events

        window = audit_window_events(
            cycles,
            results,
            window_id,
            maximum_trigger_error_counts,
            complete=replay_complete and not issues,
            query_id=query_id,
        )
        report.update(prediction_passed=report["passed"], window=window)
        report["passed"] = report["passed"] and window["passed"]
    return report
