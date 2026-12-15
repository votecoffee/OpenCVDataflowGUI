"""Show an arrival monitor entering a hold on the recorded query gap."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_encoder_queries_missing_sample.json"
PROJECT = "conveyor_encoder_query_hold_replay.json"


def build(case):
    output = case / PROJECT
    if output.exists():
        raise FileExistsError(f"Preserving existing {PROJECT}")
    with ProjectSession.open(case / SOURCE) as session:
        graph = session.graph
        previous = graph.blocks["earlier_window"]
        previous.name = "Arrival window · observe gap"
        guarded = graph.add(
            session.registry.create(
                previous.type_id,
                block_id="guarded_window",
                parameters={**previous.parameters, "missing_query_hold_count": 1},
            )
        )
        guarded.name = "Arrival window · hold on gap"
        guarded.position = [previous.position[0], previous.position[1] + 270]
        graph.connect("query", "value", guarded.id, "encoder")
        graph.connect("query", "report", guarded.id, "encoder_report")
        graph.connect("arrival_offset", "arrivals", guarded.id, "arrivals")
        note = graph.blocks["note"]
        note.name = "Compare arrival monitoring with an encoder query hold"
        note.description = (
            "Run All. Both monitors receive the same count and arrival events. The hold "
            "monitor also reads the query reports. At cycle 20 it holds on the missing "
            "reading and stays held when encoder readings resume."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
