"""Run a saved project without Qt, including repeatable verification receipts."""

import argparse
import itertools
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from .blocks import builtin_registry
from .core import Graph
from .diagnostics import exception_message
from .parallel_inspection import ParallelInspect
from .payloads import ImagePyramid, describe_value
from .plugins import load_plugin
from .queued_execution import QueuedExecution, background_queue
from .replay import replay_sources
from .run_profiles import GRAPHICS_MODES, PROFILES
from .scheduling import MAX_BRANCH_WORKERS
from .toolblocks import ToolBlock


def select_emission_ports(graph, references):
    """Validate requested top-level output ports before the graph starts."""
    selected = {}
    for reference in references:
        if not isinstance(reference, str):
            raise ValueError("Use BLOCK:PORT to select an output")
        block_id, separator, name = reference.rpartition(":")
        if not separator or not block_id or not name:
            raise ValueError(f"Use BLOCK:PORT to select an output, got {reference!r}")
        block = graph.blocks.get(block_id)
        if (
            block is None
            or block.layout_only
            or name not in {port.name for port in block.execution_outputs}
        ):
            raise ValueError(f"Unknown top-level output {reference!r}")
        selected.setdefault(block_id, set()).add(name)
    return selected


def describe(graph, *, capture=None):
    records = []
    for block in graph.processing_blocks():
        result = block.last_result
        record = {
            "id": block.id,
            "name": block.name,
            "type": block.type_id,
            "state": block.state,
            **({"error_kind": block.error_kind} if block.error_kind else {}),
            "recipe": block.last_recipe_ref,
            "recipe_parameters": block.last_recipe_parameters,
            "elapsed_ms": block.elapsed_ms,
            "timing": block.timing.snapshot(),
            "score": result.score if result else None,
            "message": block.error or (result.message if result else ""),
            "outputs": {
                p.name: describe_value(result.outputs[p.name])
                for p in block.execution_outputs
                if p.kind not in ("image", "depth", "pyramid")
                and not isinstance(result.outputs[p.name], (np.ndarray, ImagePyramid))
            }
            if result
            else {},
            "payloads": result.payloads if result else {},
            "emitted": {name: len(packets) for name, packets in block.current_emissions.items()},
        }
        names = capture.get(block.id) if capture else None
        if names:
            record["emission_packets"] = {
                name: [
                    deepcopy({"value": describe_value(packet.value), "payload": packet.payload})
                    for packet in block.current_emissions.get(name, ())
                ]
                for name in sorted(names)
            }
        if isinstance(block, ToolBlock):
            record["children"] = describe(block.graph)
        elif isinstance(block, ParallelInspect):
            record["inspection_preview"] = describe(block.graph)
            record["preview_index"] = block.last_preview_index
        records.append(record)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--repeat", type=int, default=1, help="Run the graph this many times")
    parser.add_argument(
        "--all-images",
        action="store_true",
        help="Run a finite file sequence to completion",
    )
    parser.add_argument("--profile", choices=PROFILES, help="Override the saved run profile")
    parser.add_argument(
        "--result-graphics",
        choices=GRAPHICS_MODES,
        help="Override the project's default for optional result graphics",
    )
    parser.add_argument(
        "--branch-workers",
        choices=["auto", *(str(n) for n in range(1, MAX_BRANCH_WORKERS + 1))],
        help="Override the root graph's saved branch worker setting",
    )
    parser.add_argument(
        "--plugin",
        type=Path,
        action="append",
        default=[],
        help="Explicitly execute a trusted Python plugin before loading the project",
    )
    parser.add_argument(
        "--report", type=Path, help="Create a JSON receipt; existing files are preserved"
    )
    parser.add_argument(
        "--capture-emissions",
        action="append",
        default=[],
        metavar="BLOCK:PORT",
        help="Include fresh packets from a top-level output in the report (repeatable)",
    )
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.capture_emissions and not args.report:
        parser.error("--capture-emissions requires --report")
    graph = None
    queued = None
    try:
        if args.report and args.report.exists():
            raise FileExistsError(f"Report already exists: {args.report}")
        registry = builtin_registry()
        for plugin in args.plugin:
            load_plugin(plugin, registry)
        graph = Graph.load(args.project, registry)
        capture = select_emission_ports(graph, args.capture_emissions)
        if args.profile:
            graph.set_run_profile(args.profile)
        if args.result_graphics is not None:
            graph.set_graphics_mode(args.result_graphics)
        if args.branch_workers is not None:
            graph.set_branch_workers(
                "auto" if args.branch_workers == "auto" else int(args.branch_workers)
            )
        if args.all_images and not graph.has_finite_sources():
            raise ValueError("--all-images requires a finite file source (repeat=stop)")
        if background_queue(graph) is not None:
            queued = QueuedExecution(graph, registry)
            queued.start()
        runs = []
        passed = True
        for index in itertools.count() if args.all_images else range(args.repeat):
            if queued is None and graph.sources_exhausted():
                break
            started = time.perf_counter()
            if queued is not None:
                if not queued.run_one():
                    break
            else:
                graph.run()
            records = describe(graph, capture=capture) if args.report else []
            blocks = list(graph.processing_blocks())
            ok = all(b.state in ("pass", "waiting", "inactive") for b in blocks)
            passed = passed and ok
            if args.report:
                runs.append(
                    {
                        "run": index + 1,
                        "passed": ok,
                        "elapsed_ms": (time.perf_counter() - started) * 1000,
                        "blocks": records,
                    }
                )
            print(f"Run {index + 1}: {'PASS' if ok else 'FAIL'} ({len(blocks)} blocks)")
            for block in blocks:
                if block.state not in ("pass", "waiting", "inactive"):
                    message = block.error or (
                        block.last_result.message if block.last_result else ""
                    )
                    print(f"  {block.name}: {block.state} · {message}")
            # Errors before a source advances its cursor can never reach EOF.
            if args.all_images and any(
                source.finite_source and source.state == "error" and not source.exhausted
                for source in replay_sources(graph)
            ):
                break
        if queued is not None:
            queued.close()
            queued = None
        graph.close()
        passed = passed and not graph.program_status()["error"]
        if args.report:
            # Ports of kind number may contain NumPy scalar objects.
            content = (
                json.dumps(
                    {
                        "project": str(args.project),
                        "run_profile": graph.run_profile.name,
                        "branch_workers": graph.branch_workers,
                        "graphics_mode": graph.graphics_mode,
                        "passed": passed,
                        "runs": runs,
                        "ticket_results": graph.ticket_results.snapshot(),
                        "activity": graph.activity.snapshot(),
                        "active_recipe": graph.recipes.active_ref(),
                        "program": graph.program_status(),
                    },
                    indent=2,
                    allow_nan=False,
                    default=lambda value: value.item(),
                )
                + "\n"
            )
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(content)
        return 0 if passed else 1
    except (Exception, SystemExit) as exc:
        print(exception_message(exc), file=sys.stderr)
        return 2
    finally:
        if queued is not None:
            queued.close()
        if graph is not None:
            graph.close()


if __name__ == "__main__":
    sys.exit(main())
