"""Route individually ticketed conveyor arrivals in an offline project."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_encoder_query_hold_replay.json"
PROJECT = "conveyor_arrival_handoff_replay.json"


def build(case):
    output = case / PROJECT
    if output.exists():
        raise FileExistsError(f"Preserving existing {PROJECT}")
    with ProjectSession.open(case / SOURCE) as session:
        graph = session.graph
        graph.blocks["query"].parameters["path"] = "assets/encoder_queries_irregular.json"
        unpack = graph.add(
            session.registry.create("sequence.unpack_conveyor_arrivals", block_id="arrival_records")
        )
        unpack.position = [2550, 1340]
        route = graph.add(
            session.registry.create(
                "flow.case",
                block_id="arrival_route",
                parameters={"path": "value.window_query_count", "cases": [329]},
            )
        )
        route.name = "Route by recorded encoder count"
        route.position = [2870, 1340]
        graph.connect("guarded_window", "due", unpack.id, "due")
        graph.connect(unpack.id, "arrival", route.id, "value")
        note = graph.blocks["note"]
        note.name = "Route one structured event per due conveyor arrival"
        note.description = (
            "Run All. Unpack conveyor arrivals issues one child ticket per track. "
            "The replay sends the event at query 294 to Default and query 329 to Case 1. "
            "Inspect each record for its original encoder query, camera capture and qualification."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
