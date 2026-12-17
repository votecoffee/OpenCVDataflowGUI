"""JSON command interface for assistants authoring and reviewing saved projects."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import cv2

from .assistant_api import (
    API_VERSION,
    ProjectSession,
    ProjectValidationError,
    RevisionConflict,
    block_schema,
    catalog,
    make_registry,
    validate_graph,
)
from .diagnostics import exception_message
from .example_notes import example_note, example_query_terms, matches_example
from .plugin_contracts import PLUGIN_API_VERSION
from .port_types import connection_mode
from .project_schema import PROJECT_SCHEMA_REVISION, PROJECT_SCHEMA_VERSION, project_revision


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__}")


def _read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON field {key!r}")
            result[key] = value
        return result

    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid JSON {value}")),
    )


def example_index(root, query=""):
    """Search public example paths and notes without loading any project."""
    root = Path(root).resolve()
    folders = (
        "applications",
        "demos",
        "industrial integration",
        "Simple Plugins",
        "opencv tools",
        "OpenCV Python Samples",
        "custom tools",
        "control flow tools",
        "skimage tools",
        "SimpleITK Tools",
        "user_tools",
    )
    terms = example_query_terms(query)
    records = []
    note_cache = {}
    visible = None
    if (root / ".git").exists():
        result = subprocess.run(
            [
                "git",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                "examples",
            ],
            cwd=root,
            capture_output=True,
            check=True,
        )
        visible = {
            os.fsdecode(path).replace("\\", "/") for path in result.stdout.split(b"\0") if path
        }
    for category in folders:
        for path in sorted((root / "examples" / category).rglob("*.json")):
            relative = path.relative_to(root)
            if category == "Simple Plugins" and any(
                part.casefold() == "dev" for part in relative.parts[2:]
            ):
                continue
            if visible is not None and relative.as_posix() not in visible:
                continue
            if any(part.casefold() in {"private", "cognextools"} for part in relative.parts):
                continue
            if path.stat().st_size > 4 * 1024 * 1024:
                continue
            note = example_note(path, note_cache)
            if not matches_example(terms, relative, note):
                continue
            try:
                data = _read(path)
                project_revision(data)
            except ValueError, OSError:
                continue
            if not isinstance(data.get("blocks"), list) or "connections" not in data:
                continue
            readme = path.parent / "README.md"
            records.append(
                {
                    "project": str(path),
                    "category": category,
                    "readme": str(readme) if readme.is_file() else None,
                    "block_types": sorted({b["type"] for b in data["blocks"]}),
                    **({"note": note._asdict()} if note else {}),
                }
            )
    return records


def _parser():
    parser = Parser(description=__doc__)
    parser.add_argument(
        "--plugin",
        type=Path,
        action="append",
        default=[],
        help="Explicitly execute a trusted Python plugin",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Protocol version and environment")
    p = sub.add_parser("catalog", help="Search registered and optional block IDs")
    p.add_argument("--query", default="")
    p = sub.add_parser("describe", help="Resolve one block's ports and parameter constraints")
    p.add_argument("type_id")
    p = sub.add_parser("compatibility", help="Check declared port kinds without running a block")
    p.add_argument("source_kind")
    p.add_argument("target_kind")
    p = sub.add_parser("examples", help="Find public project examples in a source checkout")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--query", default="", help="Search the path, inspection subject and expected result"
    )
    p = sub.add_parser("migrate", help="Report project upgrades or save a separate upgraded copy")
    p.add_argument("project", type=Path)
    p.add_argument("--output", type=Path, help="Write to a new project file")
    for name in ("inspect", "validate", "apply", "run", "run-validation", "export", "export-model"):
        p = sub.add_parser(name)
        p.add_argument("project", type=Path)
        if name == "apply":
            p.add_argument("--operations", type=Path, required=True)
            p.add_argument("--output", type=Path)
            p.add_argument("--expected-revision")
            p.add_argument("--dry-run", action="store_true")
        if name == "run":
            p.add_argument("--repeat", type=int, default=1)
            p.add_argument("--all-images", action="store_true")
            p.add_argument("--max-runs", type=int, default=1000)
            p.add_argument("--profile", choices=("debug", "balanced", "lean"))
            p.add_argument("--result-graphics", choices=("inherit", "on", "off"))
            p.add_argument("--branch-workers", type=str)
            p.add_argument("--report", type=Path)
            p.add_argument(
                "--capture-emissions",
                action="append",
                default=[],
                metavar="BLOCK:PORT",
                help="Include fresh packets from a top-level output in the report (repeatable)",
            )
            p.add_argument("--summary", action="store_true", help="Return a compact run response")
            p.add_argument("--artifacts", type=Path, help="New directory for final review previews")
        if name == "run-validation":
            p.add_argument("--set", required=True, dest="set_id")
            p.add_argument("--report", type=Path, required=True)
            p.add_argument("--profile", choices=("debug", "balanced", "lean"))
            p.add_argument("--summary", action="store_true")
        if name == "export":
            p.add_argument("--format", choices=("html", "xml"), required=True)
            p.add_argument("--output", type=Path, required=True)
        if name == "export-model":
            p.add_argument("--block", required=True)
            p.add_argument(
                "--output", type=Path, required=True, help="New self-contained bundle folder"
            )
            p.add_argument(
                "--preprocessing", type=Path, help="Optional expected per-input preprocessing JSON"
            )
    p = sub.add_parser(
        "audit-conveyor-witnesses", help="Account for every witness in a recorded conveyor run"
    )
    p.add_argument("receipt", type=Path, help="JSON from run --all-images --report")
    p.add_argument("--witnesses", type=Path, required=True)
    p.add_argument("--block", required=True, help="Top-level Verify conveyor crossings block ID")
    p.add_argument("--line", help="Conveyor inspection line ID if the receipt has several")
    p.add_argument("--offset", help="Apply conveyor offset block feeding a corrected verifier")
    p.add_argument("--qualification", type=Path, help="Check for independent witnesses")
    p.add_argument("--window", help="Conveyor arrival window to audit against the witness latches")
    p.add_argument("--maximum-trigger-error-counts", type=int, help="Accepted absolute latch error")
    p.add_argument(
        "--encoder-queries", help="Recorded encoder query block to check for reading gaps"
    )
    p = sub.add_parser(
        "audit-conveyor-zones", help="Check ticketed conveyor zone decisions and case routes"
    )
    p.add_argument("receipt", type=Path, help="Detailed JSON receipt with selected packet capture")
    p.add_argument("--mapper", required=True, help="Top-level Map conveyor crossings block ID")
    p.add_argument("--zone-block", required=True, help="Top-level Assign conveyor zone block ID")
    p.add_argument("--route", required=True, help="Top-level Case select block ID")
    p.add_argument(
        "--case", action="append", required=True, metavar="ZONE=PORT", help="Expected case output"
    )
    p.add_argument("--expectations", type=Path, help="Labeled conveyor arrivals and outcomes")
    p = sub.add_parser(
        "qualify-conveyor-offset", help="Fit a conveyor count offset and check a separate audit"
    )
    p.add_argument("fit_audit", type=Path)
    p.add_argument("holdout_audit", type=Path)
    p.add_argument("--maximum-residual-counts", type=int, required=True)
    p.add_argument("--minimum-pairs", type=int, default=2)
    p = sub.add_parser("new", help="Build a new project from an operation list")
    p.add_argument("--operations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--directory", type=Path, help="Original base for project-relative inputs")
    return parser


def _dispatch(args):
    if args.command == "info":
        from .program_config import DEFAULT_PROGRAM, DEFAULT_SERVICE, HOOKS

        checkout = Path(__file__).resolve().parents[2]
        checkout = checkout if (checkout / "docs" / "architecture.md").is_file() else None
        return {
            "api_version": API_VERSION,
            "plugin_api_version": PLUGIN_API_VERSION,
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "application": version("opencv-dataflow-gui"),
            "project_schema": {
                "version": PROJECT_SCHEMA_VERSION,
                "revision": PROJECT_SCHEMA_REVISION,
            },
            "transport": "local CLI / Python",
            "gui_attachment": False,
            "source_checkout": str(checkout) if checkout else None,
            "documentation": str(checkout / "docs" / "README.md") if checkout else None,
            "program_lifecycle": {
                "hooks": list(HOOKS), "defaults": DEFAULT_PROGRAM,
                "service_defaults": DEFAULT_SERVICE,
                "documentation": str(checkout / "docs/program-lifecycle.md") if checkout else None,
            },
            "commands": [
                "info",
                "catalog",
                "describe",
                "examples",
                "new",
                "inspect",
                "migrate",
                "validate",
                "apply",
                "run",
                "run-validation",
                "audit-conveyor-witnesses",
                "audit-conveyor-zones",
                "qualify-conveyor-offset",
                "export",
                "export-model",
                "compatibility",
            ],
        }, 0
    if args.command == "compatibility":
        mode = connection_mode(args.source_kind, args.target_kind)
        return {"compatible": mode is not None, "conversion": mode}, 0
    if args.command == "examples":
        return {"examples": example_index(args.root, args.query)}, 0
    if args.command == "audit-conveyor-witnesses":
        from .conveyor_witness_audit import audit_conveyor_witnesses

        qualification = _read(args.qualification) if args.qualification else None
        if args.qualification and not isinstance(qualification, dict):
            raise ValueError("Use an approved offset qualification JSON object")
        data = audit_conveyor_witnesses(
            _read(args.receipt),
            _read(args.witnesses),
            args.block,
            line_id=args.line,
            offset_id=args.offset,
            qualification=qualification,
            window_id=args.window,
            maximum_trigger_error_counts=args.maximum_trigger_error_counts,
            query_id=args.encoder_queries,
        )
        return data, 0 if data["passed"] else 1
    if args.command == "audit-conveyor-zones":
        from .conveyor_zone_audit import audit_conveyor_zones

        cases = {}
        for item in args.case:
            name, separator, port = item.rpartition("=")
            if not separator or name in cases:
                raise ValueError("Supply one --case ZONE=PORT per expected zone")
            cases[name] = port
        expectations = _read(args.expectations) if args.expectations else None
        if args.expectations and not isinstance(expectations, dict):
            raise ValueError("Use a conveyor zone expectations JSON object")
        data = audit_conveyor_zones(
            _read(args.receipt),
            args.mapper,
            args.zone_block,
            args.route,
            cases,
            expectations=expectations,
        )
        return data, 0 if data["passed"] else 1
    if args.command == "qualify-conveyor-offset":
        from .conveyor_witness_offset import qualify_conveyor_offset

        data = qualify_conveyor_offset(
            _read(args.fit_audit),
            _read(args.holdout_audit),
            maximum_residual_counts=args.maximum_residual_counts,
            minimum_pairs=args.minimum_pairs,
        )
        return data, 0 if data["passed"] else 1
    registry = make_registry(args.plugin)
    if args.command == "catalog":
        return {"blocks": catalog(registry, args.query)}, 0
    if args.command == "describe":
        return block_schema(args.type_id, registry), 0
    session = (
        ProjectSession(registry, directory=args.directory or args.output.resolve().parent)
        if args.command == "new"
        else ProjectSession.open(args.project, registry)
    )
    with session:
        if args.command == "migrate":
            report = {
                "source": str(session.source_path),
                "source_sha256": session.revision,
                "schema_version": PROJECT_SCHEMA_VERSION,
                "schema_revision": session.graph.to_dict(include_recipes=False)["schema_revision"],
                "migrations": [asdict(step) for step in session.graph.project_migrations],
                "output": None,
            }
            if args.output is not None:
                if args.output.resolve() == session.source_path:
                    raise ValueError("Choose a separate destination for the migrated project")
                report["output"] = session.save(args.output)
            return report, 0
        if args.command == "run-validation":
            if args.report.exists():
                raise FileExistsError(f"Report already exists: {args.report}")
            if args.profile:
                session.graph.set_run_profile(args.profile)
            report = session.run_validation(args.set_id)
            with args.report.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
            data = (
                {
                    "summary": report["summary"],
                    "classification": report.get("classification", {}).get("summary"),
                    "detection": report.get("detection", {}).get("summary"),
                }
                if args.summary
                else report
            )
            return data, 0 if report["summary"]["passed"] else 1
        if args.command == "export-model":
            from .model_contracts import export_contract

            document = export_contract(
                session.graph.blocks[args.block], args.output,
                preprocessing=_read(args.preprocessing) if args.preprocessing else None,
            )
            return {"directory": str(args.output.resolve()), "contract": document,
                    "processing_executed": False}, 0
        if args.command == "inspect":
            return session.inspect(), 0
        if args.command == "validate":
            data = validate_graph(session.graph)
            return data, 0 if data["valid"] else 1
        if args.command in ("new", "apply"):
            destination = args.output or session.source_path
            if (
                args.command == "apply"
                and destination.exists()
                and not args.dry_run
                and args.expected_revision is None
            ):
                raise RevisionConflict("Existing destination requires --expected-revision")
            if (
                args.command == "apply"
                and args.expected_revision is not None
                and destination.resolve() == session.source_path
                and session.revision != args.expected_revision
            ):
                raise RevisionConflict("Source revision changed; inspect it again")
            data = session.apply(_read(args.operations))
            if args.command == "apply" and args.dry_run:
                return {**data, "saved": False}, 0
            saved = session.save(
                destination,
                expected_revision=(args.expected_revision if args.command == "apply" else None),
            )
            return {**saved, "validation": data["validation"], "saved": True}, 0
        if args.command == "run":
            if args.capture_emissions and args.summary and not args.report:
                raise ValueError("--capture-emissions with --summary requires --report")
            if args.report and args.report.exists():
                raise FileExistsError(f"Report already exists: {args.report}")
            if args.artifacts and args.artifacts.exists():
                raise FileExistsError(f"Artifacts directory already exists: {args.artifacts}")
            if args.profile:
                session.graph.set_run_profile(args.profile)
            if args.result_graphics:
                session.graph.set_graphics_mode(args.result_graphics)
            if args.branch_workers:
                session.graph.set_branch_workers(
                    "auto" if args.branch_workers == "auto" else int(args.branch_workers)
                )
            data = session.run(
                repeat=args.repeat,
                all_images=args.all_images,
                max_runs=args.max_runs,
                capture_emissions=args.capture_emissions,
            )
            if args.artifacts:
                from .assistant_artifacts import export_previews

                data["artifacts"] = export_previews(session.graph, args.artifacts)
            # The CLI session ends here; capture shutdown diagnostics in the receipt.
            session.close()
            data["program"] = session.graph.program_status()
            data["activity"] = session.graph.activity.snapshot()
            data["passed"] = data["passed"] and not data["program"]["error"]
            if args.report:
                with args.report.open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(
                        json.dumps(data, indent=2, allow_nan=False, default=_json_default) + "\n"
                    )
            if args.summary:
                failures = {}

                def collect(records, scope=()):
                    for record in records:
                        if record["state"] not in ("pass", "waiting", "inactive"):
                            failures[(*scope, record["id"])] = {
                                "scope": list(scope),
                                "id": record["id"],
                                "name": record["name"],
                                "state": record["state"],
                                "message": record["message"],
                            }
                        for field in ("children", "inspection_preview"):
                            collect(record.get(field, ()), (*scope, record["id"]))

                for run in data["runs"]:
                    collect(run["blocks"])
                data = {
                    "passed": data["passed"],
                    "complete": data["complete"],
                    "stop_reason": data["stop_reason"],
                    "run_count": len(data["runs"]),
                    "failures": list(failures.values()),
                    "program_error": session.graph.program_status()["error"] or None,
                    "report": str(args.report.resolve()) if args.report else None,
                    "artifacts_manifest": (
                        str(args.artifacts.resolve() / "manifest.json") if args.artifacts else None
                    ),
                }
            return data, 0 if data["passed"] else 1
        if args.command == "export":
            if args.output.exists():
                raise FileExistsError(f"Export already exists: {args.output}")
            if args.format == "html":
                from .program_documentation import render_program_documentation

                content = render_program_documentation(session.graph, args.project.stem)
                with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(content)
            else:
                from .project_xml import export_project_xml

                # Reserve the destination before calling the existing atomic XML exporter.
                with args.output.open("x"):
                    pass
                try:
                    export_project_xml(session.graph.to_dict(), args.output)
                except BaseException:
                    args.output.unlink(missing_ok=True)
                    raise
            return {"path": str(args.output.resolve()), "format": args.format}, 0
    raise ValueError("Unsupported command")


@contextmanager
def _redirect_diagnostics():
    """Keep stdout available for the receipt when native code writes to its descriptor."""
    stdout = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            destination, diagnostics = stdout.fileno(), sys.stderr.fileno()
        except (AttributeError, OSError):
            yield
            return
        stdout.flush()
        inheritable = os.get_inheritable(destination)
        with os.fdopen(os.dup(destination), "wb", buffering=0) as saved:
            os.dup2(diagnostics, destination, inheritable=inheritable)
            try:
                yield
            finally:
                os.dup2(saved.fileno(), destination, inheritable=inheritable)


def main(argv=None):
    """Emit one versioned JSON response. Diagnostics go to stderr."""
    try:
        with _redirect_diagnostics():
            args = _parser().parse_args(argv)
            data, code = _dispatch(args)
        response = {"api_version": API_VERSION, "ok": code == 0, "data": data}
        text = json.dumps(response, allow_nan=False, default=_json_default)
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and exc.code == 0:  # --help
            return 0
        code = 3 if isinstance(exc, RevisionConflict) else 2
        text = json.dumps(
            {
                "api_version": API_VERSION,
                "ok": False,
                "error": {
                    "type": type(exc).__name__,
                    "message": exception_message(exc),
                    **({"issues": exc.issues} if isinstance(exc, ProjectValidationError) else {}),
                },
            },
            allow_nan=False,
        )
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
