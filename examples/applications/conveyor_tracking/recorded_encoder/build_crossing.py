"""Add a finite inspection line to the independent conveyor projection replay."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent


def build(case):
    output = case / "conveyor_crossing_replay.json"
    if output.exists():
        raise FileExistsError("Preserving the existing crossing example")
    with ProjectSession.open(case / "conveyor_projection_replay.json") as session:
        graph = session.graph
        monitor = graph.add(
            session.registry.create(
                "sequence.conveyor_line_crossings",
                block_id="crossing",
                parameters={
                    "line_start": [141.0, 48.0],
                    "line_end": [141.0, 78.0],
                    "maximum_bracket_counts": 12,
                },
            )
        )
        monitor.name = "Downstream inspection line"
        monitor.position = [1620, 310]
        graph.connect("project", "projection", "crossing", "projection")
        graph.connect("project", "report", "crossing", "projection_report")
        note = graph.blocks["note"]
        note.name = "Report a crossing downstream of the camera"
        note.description = (
            "Run All. The line at X=141 spans the second conveyor lane outside the camera field. "
            "Inspect cycle 12 for the crossing bracket and separate camera and encoder tickets."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
