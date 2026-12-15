"""Add an arrival-window monitor to the independent conveyor replay."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
PROJECT = "conveyor_arrival_window_replay.json"


def build(case):
    output = case / PROJECT
    if output.exists():
        raise FileExistsError(f"Preserving existing {PROJECT}")
    with ProjectSession.open(case / "conveyor_offset_independent_replay.json") as session:
        graph = session.graph
        window = graph.add(
            session.registry.create(
                "sequence.conveyor_arrival_window",
                block_id="arrival_window",
                parameters={"lead_counts": 1, "lag_counts": 1},
            )
        )
        window.position = [2240, 850]
        graph.connect("arrival_offset", "arrivals", window.id, "arrivals")
        graph.connect("query", "value", window.id, "encoder")
        note = graph.blocks["note"]
        note.name = "Watch recorded encoder queries reach arrival windows"
        note.description = (
            "Run All. A six-count step skips the first window. The query at 327 is inside "
            "the second window and emits its arrival once. Inspect Conveyor arrival window."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
