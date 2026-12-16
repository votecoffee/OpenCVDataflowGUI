"""Compare audited belt arrivals with independently labeled outcomes."""

import hashlib
import json
from collections import Counter, defaultdict
from math import dist, isfinite

from .conveyor_witness import _capture_key

LABEL_SCHEMA = "conveyor_zone_expectations_v1"
OUTCOME_FIELDS = {"assigned": "zone", "held": "reason"}


def _label(value):
    return isinstance(value, str) and bool(value.strip()) and value.strip() == value


def _finite(value):
    try:
        return type(value) in (float, int) and isfinite(value)
    except OverflowError:
        return False


def _point(value):
    return isinstance(value, list) and len(value) == 2 and all(_finite(v) for v in value)


def _read_labels(document):
    if not isinstance(document, dict) or document.get("schema") != LABEL_SCHEMA:
        raise ValueError(f"Supply a {LABEL_SCHEMA} document")
    tolerance = document.get("maximum_position_error")
    if not _finite(tolerance) or tolerance < 0:
        raise ValueError("Maximum position error must be finite and nonnegative")
    if not all(_label(document.get(field)) for field in ("plane_frame", "units")):
        raise ValueError("Name the expectation file's physical frame and units")
    rows = document.get("arrivals")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Declare at least one labeled conveyor arrival")
    labels = []
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not _label(row.get("id")) or row["id"] in ids:
            raise ValueError("Use a unique ID for each labeled arrival")
        identifier = row["id"]
        ids.add(identifier)
        count, point, capture = (
            row.get("query_count"),
            row.get("point_physical"),
            row.get("capture"),
        )
        if type(count) is not int or not _point(point):
            raise ValueError(
                f"Arrival {identifier!r} requires a whole query count and a finite point"
            )
        if not isinstance(capture, dict) or not _label(capture.get("source")):
            raise ValueError(f"Arrival {identifier!r} requires a stable capture identity")
        try:
            key = _capture_key(
                {**capture, "model": "flow_ticket_v1", "session": "external", "sequence": 1}
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid capture identity for arrival {identifier!r}") from exc
        outcome = row.get("outcome")
        status = outcome.get("status") if isinstance(outcome, dict) else None
        field = OUTCOME_FIELDS.get(status) if isinstance(status, str) else None
        if not field or set(outcome) != {"status", field} or not _label(outcome.get(field)):
            raise ValueError(f"Declare the assigned zone or the hold reason for {identifier!r}")
        labels.append(((key, count), row))
    return tolerance, labels


def compare_zone_expectations(document, arrivals):
    """Require a mutually unique label within the physical tolerance for each observed arrival."""
    tolerance, labels = _read_labels(document)
    issues = []
    observed = defaultdict(list)
    for index, row in enumerate(arrivals):
        context = {"arrival_ticket": row["arrival_ticket"], "cycle": row["cycle"]}
        if any(row[field] != document[field] for field in ("plane_frame", "units")):
            issues.append({"code": "expectation_coordinate_mismatch", **context})
            continue
        try:
            capture = _capture_key(row["capture"])
            if type(row["query_count"]) is not int or not _point(row["point_physical"]):
                raise ValueError("Invalid query count or physical point")
        except ValueError, TypeError, OverflowError:
            issues.append({"code": "invalid_expectation_observation", **context})
            continue
        observed[capture, row["query_count"]].append(index)

    options = []
    used = Counter()
    for key, label in labels:
        matches = {}
        for index in observed.get(key, ()):
            error = dist(label["point_physical"], arrivals[index]["point_physical"])
            if error <= tolerance:
                matches[index] = error
        used.update(matches.keys())
        options.append(matches)

    results = []
    for (key, label), matches in zip(labels, options, strict=True):
        result = {
            "id": label["id"],
            "capture": label["capture"],
            "query_count": label["query_count"],
            "expected_point": label["point_physical"],
            "expected": label["outcome"],
        }
        if not matches:
            nearest = min(
                (
                    dist(label["point_physical"], arrivals[index]["point_physical"])
                    for index in observed.get(key, ())
                    if index not in used
                ),
                default=None,
            )
            status = "expected_arrival_missing" if nearest is None else "position_outside_tolerance"
            if nearest is not None and isfinite(nearest):
                result["nearest_position_error"] = nearest
        elif len(matches) != 1 or any(used[index] != 1 for index in matches):
            status = "ambiguous_expected_arrival"
            result["candidate_tickets"] = [arrivals[index]["arrival_ticket"] for index in matches]
        else:
            [index] = matches
            arrival = arrivals[index]
            outcome = {"status": arrival["status"]}
            field = OUTCOME_FIELDS.get(arrival["status"])
            if field:
                outcome[field] = arrival.get(field)
            status = "verified" if outcome == label["outcome"] else "expected_outcome_mismatch"
            result.update(
                arrival_ticket=arrival["arrival_ticket"],
                actual=outcome,
                observed_point=arrival["point_physical"],
                position_error=matches[index],
            )
        result["status"] = status
        results.append(result)
        if status != "verified":
            issues.append({"code": status, "expectation_id": label["id"]})
    for group in observed.values():
        for index in group:
            if index not in used:
                row = arrivals[index]
                issues.append(
                    {
                        "code": "unexpected_arrival",
                        "arrival_ticket": row["arrival_ticket"],
                        "cycle": row["cycle"],
                    }
                )
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "maximum_position_error": tolerance,
        "plane_frame": document["plane_frame"],
        "units": document["units"],
        "counts": dict(sorted(Counter(row["status"] for row in results).items())),
        "arrivals": results,
        "issues": issues,
    }
