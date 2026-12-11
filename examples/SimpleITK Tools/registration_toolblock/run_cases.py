"""Replay a paired-volume manifest through the saved registration ToolBlock."""

import argparse
import json
from collections import Counter
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.simpleitk_coordinates import medical_coordinate_rows

HERE = Path(__file__).resolve().parent
FILE_ROLES = ("fixed", "moving", "moving_labels", "reference_labels")
MAX_CASES = 64
MAX_MANIFEST_BYTES = 256 * 1024


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate manifest key: {key}")
        result[key] = value
    return result


def read_cases(path):
    with path.open("rb") as manifest:
        data = manifest.read(MAX_MANIFEST_BYTES + 1)
    if len(data) > MAX_MANIFEST_BYTES:
        raise ValueError("Case manifest exceeds 256 KiB")
    cases = json.loads(data, object_pairs_hook=unique_keys)
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        raise ValueError(f"Supply 1 to {MAX_CASES} paired cases")
    identifiers = set()
    for case in cases:
        if (
            not isinstance(case, dict)
            or not {"id", "files"} <= case.keys()
            or (case.keys() - {"id", "files", "shift_xyz", "settings"})
        ):
            raise ValueError("A case needs an id and files, with optional shift_xyz and settings")
        name, files = case["id"], case["files"]
        if not isinstance(name, str) or not 1 <= len(name) <= 128 or name.strip() != name:
            raise ValueError("Case IDs must contain 1 to 128 characters without outer spaces")
        if name in identifiers:
            raise ValueError(f"Duplicate case ID: {name}")
        identifiers.add(name)
        if (
            not isinstance(files, dict)
            or files.keys() != set(FILE_ROLES)
            or any(
                not isinstance(value, str) or not value.strip() or "\0" in value
                for value in files.values()
            )
        ):
            raise ValueError(f"Case {name} must supply all four medical file roles")
        shift = medical_coordinate_rows([case.get("shift_xyz", [0, 0, 0])], "shift_xyz")
        if shift.shape != (1, 3):
            raise ValueError(f"Case {name} shift_xyz must be a finite physical XYZ vector")
        if not isinstance(case.get("settings", {}), dict):
            raise ValueError(f"Case {name} settings must be a parameter object")
    return cases


def case_operations(case, directory):
    edits = []
    for role, value in case["files"].items():
        edits.append(
            {
                "op": "update",
                "id": f"{role}_input",
                "fields": {
                    "parameters": {"path": str((directory / value).resolve())},
                    "ticket_settings": {"mode": "fixed", "value": case["id"]},
                },
            }
        )
    x, y, z = case.get("shift_xyz", (0, 0, 0))
    matrix = [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]
    for block_id in ("shift_intensity", "shift_labels"):
        edits.append(
            {
                "op": "update",
                "id": block_id,
                "fields": {"parameters": {"output_to_input": matrix}},
            }
        )
    edits.append(
        {
            "op": "update",
            "id": "registration",
            "fields": {"parameters": case.get("settings", {})},
        }
    )
    return edits


def run_case(case, directory, project, profile):
    row = {"case": case["id"], "state": "error"}
    try:
        with ProjectSession.open(project) as session:
            session.apply(case_operations(case, directory))
            session.graph.set_run_profile(profile)
            receipt = session.run()
    except (ValueError, OSError) as exc:
        return {**row, "message": str(exc)}

    if not receipt["runs"]:
        return {**row, "message": f"No case executed: {receipt['stop_reason']}"}
    (run,) = receipt["runs"]
    blocks = {block["id"]: block for block in run["blocks"]}
    row["elapsed_ms"] = run["elapsed_ms"]
    error = next((b for b in blocks.values() if b["state"] == "error"), None)
    if error is not None:
        return {**row, "message": f"{error['name']}: {error['message']}"}
    fit = blocks.get("registration")
    if fit is None or fit["type"] != "core.toolblock":
        return {**row, "message": "The project did not run a registration ToolBlock"}
    payload = fit["payloads"].get("metrics", {})
    ticket = payload.get("ticket", {})
    if fit["emitted"].get("metrics") != 1 or ticket.get("value") != case["id"]:
        return {**row, "message": "The ToolBlock did not emit this case's metrics"}
    outputs = fit["outputs"]
    record = outputs.get("transform_record")
    if (
        "offset_xyz" not in outputs
        or "metrics" not in outputs
        or not isinstance(record, dict)
        or "revision" not in record
    ):
        return {**row, "message": "The ToolBlock did not emit a complete registration report"}
    return {
        **row,
        "state": "pass" if receipt["passed"] else "fail",
        "ticket": ticket,
        "fail_reasons": payload.get("outcome", {}).get("fail_reasons", []),
        "offset_xyz": outputs["offset_xyz"],
        "transform_revision": record["revision"],
        "metrics": outputs["metrics"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="?", default=HERE / "cases.json")
    parser.add_argument("--project", type=Path, default=HERE / "registration_batch.json")
    parser.add_argument("--profile", choices=("debug", "balanced", "lean"), default="lean")
    parser.add_argument("--report", type=Path, help="Write the JSON summary to a new file.")
    args = parser.parse_args()
    if args.report is not None and args.report.exists():
        parser.error(f"Report already exists: {args.report}")
    manifest = args.manifest.resolve()
    try:
        cases = read_cases(manifest)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    rows = [run_case(case, manifest.parent, args.project, args.profile) for case in cases]
    counts = Counter(row["state"] for row in rows)
    passed = counts["pass"] == len(rows)
    summary = {"passed": passed, "counts": counts, "cases": rows}
    report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.report is not None:
        try:
            with args.report.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(report)
        except OSError as exc:
            parser.error(str(exc))
    print(report, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
