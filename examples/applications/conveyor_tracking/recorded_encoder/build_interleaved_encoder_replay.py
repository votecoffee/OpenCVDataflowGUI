"""Replay three fine encoder queries for each recorded camera interval."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_arrival_lead_holdout.json"
PROJECT = "conveyor_interleaved_encoder_replay.json"


def build(case):
    output = case / PROJECT
    if output.exists():
        raise FileExistsError(f"Preserving existing {PROJECT}")
    with ProjectSession.open(case / SOURCE) as session:
        graph = session.graph
        graph.remove("arrival_window")
        graph.blocks["frames"].parameters["cycles_per_frame"] = 3
        graph.blocks["query"].parameters["step"] = 2
        graph.blocks["crossing"].parameters["maximum_estimate_shift_counts"] = 2
        note = graph.blocks["note"]
        note.name = "Replay encoder updates between recorded camera frames"
        note.description = (
            "Run All. Image file issues a new capture every three cycles. The encoder "
            "issues a reading every cycle. Inspect Conveyor projection and Earlier arrival "
            "window to see a trigger based on the retained camera snapshot."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
