"""Qualify a whole-count conveyor correction on a separate recorded replay."""

from fractions import Fraction
from statistics import median

from .conveyor_witness import _capture_key
from .conveyor_witness_audit import _timing_error


def _measurements(audit):
    if isinstance(audit, dict) and "api_version" in audit:
        audit = audit.get("data")
    if not isinstance(audit, dict) or audit.get("model") != "conveyor_witness_audit_v1":
        raise ValueError("Use JSON from audit-conveyor-witnesses")
    if audit.get("estimate_basis", "crossing") != "crossing":
        raise ValueError("Fit the offset with audits of original crossing counts")
    if (
        not isinstance(audit.get("line"), list)
        or not isinstance(audit.get("spatial"), dict)
        or not audit["spatial"].get("root_id")
        or not audit.get("run_id")
        or not audit.get("witness_sha256")
        or not isinstance(audit.get("witnesses"), list)
    ):
        raise ValueError("Regenerate the witness audit with line and camera frame information")
    samples = []
    for row in audit["witnesses"]:
        error = _timing_error(row)
        if error is None:
            continue
        [prediction] = row["predictions"]
        samples.append(
            {
                "witness_id": row["witness_id"],
                "capture": _capture_key(prediction["capture"]),
                "direction": row["direction"],
                "error_counts": error,
            }
        )
    return audit, samples


def _cohort(audit, samples, offset):
    errors = [row["error_counts"] for row in samples]
    residuals = [error - offset for error in errors] if offset is not None else []
    return {
        "run_id": audit["run_id"],
        "witness_sha256": audit["witness_sha256"],
        "project_revision": audit.get("project_revision"),
        "witness_count": len(audit["witnesses"]),
        "measurement_count": len(samples),
        "max_absolute_error_counts": max(map(abs, errors), default=None),
        "max_absolute_residual_counts": max(map(abs, residuals), default=None),
        "pairs": [
            {
                "witness_id": row["witness_id"],
                "capture": list(row["capture"]),
                "error_counts": row["error_counts"],
                "residual_counts": row["error_counts"] - offset if offset is not None else None,
            }
            for row in samples
        ],
    }


def qualify_conveyor_offset(fit, holdout, *, maximum_residual_counts, minimum_pairs=2):
    """Fit the median signed error and test that same integer on held-out pairs."""
    if type(maximum_residual_counts) is not int or maximum_residual_counts < 0:
        raise ValueError("Maximum residual must be a nonnegative whole count")
    if type(minimum_pairs) is not int or minimum_pairs < 2:
        raise ValueError("Specify at least two witness pairs per recording")
    fit, fit_samples = _measurements(fit)
    holdout, hold_samples = _measurements(holdout)

    reasons = []
    fit_keys = {row["capture"] for row in fit_samples}
    hold_keys = {row["capture"] for row in hold_samples}
    if (
        fit["run_id"] == holdout["run_id"]
        or fit["witness_sha256"] == holdout["witness_sha256"]
        or fit_keys & hold_keys
    ):
        reasons.append("recordings_overlap")
    if fit["line"] != holdout["line"] or fit["spatial"] != holdout["spatial"]:
        reasons.append("line_or_camera_frame_mismatch")
    directions = {row["direction"] for row in [*fit_samples, *hold_samples]}
    if directions not in ({"positive_to_negative"}, {"negative_to_positive"}):
        reasons.append("direction_mismatch_or_missing")
    sources = {key[0] for key in fit_keys | hold_keys}
    if len(sources) != 1:
        reasons.append("camera_source_mismatch_or_missing")
    for name, audit, samples, keys in (
        ("fit", fit, fit_samples, fit_keys),
        ("holdout", holdout, hold_samples, hold_keys),
    ):
        if (
            audit.get("replay_complete") is not True
            or audit.get("issues") != []
            or audit.get("unpaired_predictions") != []
            or len(keys) != len(audit["witnesses"])
        ):
            reasons.append(f"{name}_incomplete_evidence")
        if len(samples) < minimum_pairs:
            reasons.append(f"{name}_insufficient_pairs")

    offset = (
        round(median([Fraction(row["error_counts"]) for row in fit_samples]))
        if not reasons
        else None
    )
    fit_result = _cohort(fit, fit_samples, offset)
    hold_result = _cohort(holdout, hold_samples, offset)
    if offset is not None:
        if fit_result["max_absolute_residual_counts"] > maximum_residual_counts:
            reasons.append("fit_residual_exceeds_limit")
        if hold_result["max_absolute_residual_counts"] > maximum_residual_counts:
            reasons.append("holdout_residual_exceeds_limit")
    return {
        "model": "conveyor_offset_qualification_v1",
        "passed": not reasons,
        "candidate_offset_counts": offset,
        "approved_offset_counts": offset if not reasons else None,
        "maximum_residual_counts": maximum_residual_counts,
        "minimum_pairs": minimum_pairs,
        "direction": next(iter(directions)) if len(directions) == 1 else None,
        "line": fit["line"],
        "spatial": fit["spatial"],
        "fit": fit_result,
        "holdout": hold_result,
        "reasons": reasons,
    }
